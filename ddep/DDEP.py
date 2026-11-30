"""
Learning algorithm of the library: Equilibrium Propagation applied to a system of coupled dipoles.

Principle (one training step)
-----------------------------
1. Free phase    : the input is sent into the dipole system and the dipole moments ``p_0`` are
                   computed (the "equilibrium" of the system, here the solution of M p = E).
2. Nudging       : the loss is computed on the receivers and its derivative with respect to the
                   dipole moments gives a field that "pushes" the output towards the target.
3. Nudged phase  : this field is injected back into the system (from the receivers) and the
                   resulting dipole moments ``p_beta`` are computed.
4. Update        : the gradient of the loss with respect to each dipole's inverse polarizability is
                   obtained locally from the product of the two phases, ``2 * Re(p_0 * p_beta)``.

Because the system is reciprocal (G is symmetric), these two physical "experiments" are enough to
compute the exact gradient, without backpropagating through the matrix inversion.

Classes
-------
- ``DDEP``      : a single system trained for one binary output (2 receivers).
- ``MultiDDEP`` : one-vs-rest classifier made of ``num_classes`` DDEP networks.
"""

import optuna
import pandas as pd
from tqdm.notebook import tqdm

import torch
import torch.nn as nn


class DDEP(nn.Module):
    """Implementation of the Equilibrium Propagation neural network algorithm:

    https://arxiv.org/abs/1602.05179

    Scellier, Benjamin and Yoshua Bengio.
    "Equilibrium propagation: Bridging the gap between energy-based models and backpropagation."
    Frontiers in computational neuroscience 11 (2017): 24.

    Here, the "neurons" are dipoles of a ``CoupledDipole`` system and the "weights" are the
    inverse polarizabilities (diagonal of M) of the dipoles.
    """

    def __init__(
        self,
        system,
        encoding,
        lossfn,
        optimizer=None,
        weightfn=(lambda x: x),
        device=torch.device("cpu"),
    ):
        """
        :param system: CoupledDipole object simulating the physical system
        :type system: CoupledDipole
        :param encoding: how the input data is fed into the system:
                         "tune"      -> data changes the resonance (real part of a_vec) of the emitters,
                         "amplitude" -> data is the amplitude of the field applied on the emitters
        :type encoding: str
        :param lossfn: loss function ``lossfn(y_hat, y) -> scalar tensor``
        :param optimizer: factory function ``optimizer(parameters) -> torch.optim.Optimizer``
                          (NOTE: it must be given, ``None`` cannot be called)
        :param weightfn: function applied to the weights after each update (e.g. clipping)
        :param device: torch device

        :return: Neural Network model implementing the Equilibrium propagation for Coupled Dipole method
        :rtype: nn.Module
        """
        super(DDEP, self).__init__()

        self._system = system
        self._encoding = encoding

        self._device = device
        self.to(self._device)

        # Create the Input, Output selection matrix
        #   _Win  : (N, n_emitters)   maps an input vector onto the emitter dipoles
        #   _Wout : (n_receivers, N)  picks the receiver dipoles out of the N dipole moments
        self._Win = self.create_selector("emitter")
        self._Wout = self.create_selector("receiver").mT

        # Neural Network part
        # Trainable weights: one complex inverse polarizability per dipole (shape (N,)), initialised
        # from the first sample of the system's a_vec.
        self._weight = torch.nn.Parameter(self._system.a_vec[0].clone())
        # Buffers for the field applied during the free and nudged phases, shape (batch_size, N)
        self._Efree = torch.zeros_like(self._system.a_vec)
        self._Enudged = torch.zeros_like(self._system.a_vec)

        # Index lists of the dipoles according to their role
        # _Min : emitters (inputs)
        self._Min = [
            i for i, dipole in enumerate(self._system.dipoles) if dipole.state == "emitter"
        ]
        # _M0 : NON-trainable dipoles, i.e. everything that is neither a "parameter" nor a "receiver"
        #       (emitters and obstacles). Their gradient is set to zero in backward().
        #       Note that receivers are therefore trainable too.
        self._M0 = [
            i
            for i, dipole in enumerate(self._system.dipoles)
            if ((not dipole.state == "parameter") and (not dipole.state == "receiver"))
        ]
        # _Mp : "parameter" dipoles (hidden trainable dipoles)
        self._Mp = [
            i for i, dipole in enumerate(self._system.dipoles) if dipole.state == "parameter"
        ]

        self._lossfn = lossfn
        self._optimizer = optimizer(self.parameters())  # optimizer built on self._weight
        self._weightfn = weightfn

    def forward(self, x):
        """
        Inference: free phase only.

        :param x: Input data to be processed, shape (batch_size, n_emitters)
        :type x: torch.Tensor

        :return: intensity |p|^2 measured on each receiver, shape (batch_size, n_receivers)
        :rtype: torch.Tensor
        """
        x = x.to(torch.cdouble).to(self._device)
        self.set_input(x)  # encode the input into the system (field and/or a_vec)
        p = self._system(self._Efree)  # solve M p = E
        return (p @ self._Wout.mT).abs() ** 2  # keep receivers only and measure the intensity

    def trainn(self, x, y):
        """
        One Equilibrium Propagation training step on a batch.

        :param x: input batch, shape (batch_size, n_emitters)
        :param y: target batch, shape (batch_size, n_receivers)
        """

        # Load system's input and weights
        self.set_input(x)

        # Free phase
        # p_0 is detached from the system and marked as a leaf so that autograd only computes
        # dL/dp (the derivative of the loss w.r.t. the dipole moments), not through the solver.
        p_0 = self._system(self._Efree).detach()
        p_0.requires_grad = True
        y_hat = (p_0 @ self._Wout.mT).abs() ** 2

        # Compute the nudging based on the Loss function derivative
        loss = self._lossfn(y_hat, y)
        loss.backward()
        nudging = -p_0.grad  # = -dL/dp*  (PyTorch returns the conjugate Wirtinger derivative)

        # Nudged phase: inject the (conjugated) nudging field into the system
        # (non-zero only on the receivers, since the loss only depends on them)
        self._Enudged.copy_(torch.conj_physical(nudging))
        p_beta = self._system(self._Enudged)

        # Compute and accumulate DDEP gradient
        self.backward(p_0, p_beta)

        # Updating the weights after gradient accumulation and update the Coupled Dipole M matrix
        self._optimizer.step()
        self._optimizer.zero_grad()
        self.update_weights()

    def backward(self, p_0, p_beta):
        """
        Set the gradient of the weights with the local DDEP rule.

        :param p_0: dipole moments of the free phase, shape (batch_size, N)
        :param p_beta: dipole moments of the nudged phase, shape (batch_size, N)
        """
        # Compute and set the gradient according to DDEP rule: dL/da_i = 2 Re(p_0,i * p_beta,i)
        # The result is cast to complex with a zero imaginary part, so only the real part of the
        # weights (the dipole detuning) is effectively trained.
        grad = 2 * torch.real(p_0 * p_beta).to(torch.cdouble)

        # Sum over the batch (the weights are shared by all samples)
        self._weight.grad = grad.sum(0)

        # Zerod non trainable dipoles (emitters and obstacles)
        self._weight.grad[self._M0] *= 0

    def update_weights(self):
        """
        Post-process the weights after an optimizer step and push them into the physical system.
        """
        # Apply a processing function step on the weights (clipping, etc..)
        self._weight.data.copy_(self._weightfn(self._weight))

        # update on the Coupled Dipole Matrix (same weights for every sample of the batch)
        self._system.a_vec.copy_(self._weight.data.repeat(self._system.batch_size, 1))

    def create_selector(self, d_state):
        """
        Build a (N, n_selected) 0/1 matrix selecting the dipoles with a given state.
        Column j has a single 1 on the row of the j-th dipole having the state ``d_state``.

        Thanks to https://stackoverflow.com/questions/57835411/vectorize-array-construct-matrix-with-1-in-specified-places-and-0-elsewhere

        :param d_state: "emitter", "receiver", "parameter" or "obstacle"
        :return: complex selection matrix of shape (N, n_selected)
        """
        d_lst = [i for i, dipole in enumerate(self._system.dipoles) if dipole.state == d_state]
        W = torch.zeros(
            (len(self._system.dipoles), len(d_lst)), dtype=torch.cdouble, device=self._device
        )
        W[d_lst, torch.arange(len(d_lst))] = 1

        return W

    def set_input(self, x):
        """
        Encode the input batch into the system.

        :param x: input batch, shape (batch_size, n_emitters)
        """
        if self._encoding == "tune":
            # Every emitter is driven with a unit field (same for all samples) ...
            self._Efree.copy_(
                self._Win
                @ (torch.ones(self._Win.size()[1], device=self._device, dtype=torch.cdouble))
            )

            # Copy the input as the tuning (real part of the polarizability)
            # ... and the data is encoded in the resonance of the emitters:
            # real part of a_vec on emitters = g * x (NaNs replaced by 0), imaginary part (loss) unchanged.
            # The other dipoles get the current weights of this network.
            a_vec = self._weight.data.repeat(self._system.batch_size, 1)
            a_vec[:, self._Min] = (
                torch.nan_to_num(self._system.g * x) + 1j * a_vec[:, self._Min].imag
            )
            self._system.a_vec.copy_(a_vec)

        elif self._encoding == "amplitude":
            # The data is directly the field applied on the emitters.
            # NOTE: a_vec is not reset here, so the system keeps whatever weights were written last
            #       (with MultiDDEP, all sub-networks share the same system object).
            self._Efree.copy_(x @ self._Win.mT).to(torch.cdouble)


class MultiDDEP(nn.Module):
    """Implementation of the Equilibrium Propagation neural network algorithm:

    https://arxiv.org/abs/1602.05179

    Scellier, Benjamin and Yoshua Bengio.
    "Equilibrium propagation: Bridging the gap between energy-based models and backpropagation."
    Frontiers in computational neuroscience 11 (2017): 24.

    Multi-class classifier built as "one-vs-rest": one DDEP network per class. Network k is trained
    to answer "is it class k?" on its 2 receivers ([1, 0] = yes, [0, 1] = no). At inference, the
    class whose network is the most confident wins.
    """

    def __init__(
        self,
        system,
        encoding,
        num_classes,
        lossfn,
        optimizer=None,
        weightfn=(lambda x: x),
        device=torch.device("cpu"),
    ):
        """
        :param system: CoupledDipole object, shared by all the sub-networks
        :param encoding: "tune" or "amplitude" (see DDEP.set_input)
        :param num_classes: number of classes, i.e. number of DDEP sub-networks
        :param lossfn: loss function ``lossfn(y_hat, y)``
        :param optimizer: factory ``optimizer(parameters)``, one optimizer is built per sub-network
        :param weightfn: weight post-processing function (e.g. clipping)
        :param device: torch device

        :return: Neural Network model implementing the Equilibrium propagation for Coupled Dipole method
        :rtype: nn.Module
        """
        super(MultiDDEP, self).__init__()

        self._num_classes = num_classes
        self._lossfn = lossfn
        self._device = device

        # One DDEP per class. They all use the same physical system but have their own weights.
        # NOTE: a plain Python list (not nn.ModuleList) is used, so the sub-networks are not
        #       registered as sub-modules (self.train()/self.eval()/self.parameters() do not reach them).
        self._ddep_networks = list()
        for k in range(self._num_classes):
            self._ddep_networks.append(
                DDEP(
                    system,
                    encoding,
                    lossfn,
                    optimizer=optimizer,
                    weightfn=weightfn,
                    device=device,
                )
            )

    def forward(self, x):
        """

        :param x: Input data to be processed, shape (batch_size, n_emitters)
        :type x: torch.Tensor

        :return: one-hot prediction of shape (batch_size, num_classes) when there are several
                 sub-networks, otherwise the raw receiver intensities of the single network
        :rtype: torch.Tensor
        """
        x = x.to(torch.cdouble).to(self._device)

        # Run every sub-network: each returns (batch_size, 2) intensities [yes, no]
        self.pred_lst = list()
        for k, network in enumerate(self._ddep_networks):
            self.pred_lst.append(network(x))

        if len(self.pred_lst) > 1:
            # TODO this line of code is horrific!
            # Step by step:
            #   stack            -> (batch_size, num_classes, 2)
            #   -diff(..., -1)   -> (batch_size, num_classes, 1) = yes - no : confidence of each class
            #   argmax(1)        -> index of the most confident class
            #   one_hot          -> (batch_size, num_classes) one-hot prediction
            return torch.nn.functional.one_hot(
                (-torch.diff(torch.stack(self.pred_lst, dim=1), axis=-1)).argmax(1).squeeze(),
                num_classes=self._num_classes,
            ).to(torch.double)
        else:
            return self.pred_lst[0]

    def trainn(self, train_loader, test_loader, epochs, trial=None, tracker=None):
        """
        Full training loop.

        :param train_loader: DataLoader of the training set (yields (x, y) with y one-hot)
        :param test_loader: DataLoader of the validation set (one batch is evaluated after each training batch)
        :param epochs: number of epochs
        :param trial: optional Optuna trial for reporting / pruning
        :param tracker: optional trackio run to log metrics

        :return: DataFrame with the history of weights and dipole moments of every sub-network
                 (filled only when a tracker is given)
        :rtype: pd.DataFrame
        """
        # Define the tracker to log into trackio and the table to log weights
        trk_lst = []

        ###############
        # Training Loop
        ###############
        # The progress bar counts batches (epochs * batches per epoch) and is updated manually.
        with tqdm(
            range(epochs),
            total=epochs * len(train_loader),
            unit="epochs",
            bar_format="{l_bar}{postfix}",
            leave=False,
        ) as pbar:
            pbar.set_description("Training")
            for epoch in range(epochs):
                for batch, (x, y) in enumerate(train_loader):
                    x = x.to(torch.cdouble).to(self._device)
                    y = y.to(torch.float).to(self._device)

                    ############
                    # Training
                    ############
                    self.train()
                    # Fractional epoch, used as x-axis for logging (e.g. 1.25 = a quarter into epoch 2)
                    e_step = epoch + batch / len(train_loader)

                    # Train each sub models
                    for k, network in enumerate(self._ddep_networks):
                        # TODO this line of code is horrific!
                        # Map False -> [0, 1] and True -> [1, 0]
                        # Binary target for network k: [1, 0] if the sample is of class k, else [0, 1]
                        y_sub = torch.stack(
                            [(k == y.argmax(1)).long(), (~(k == y.argmax(1))).long()], dim=-1
                        ).to(torch.double)
                        network.trainn(x, y_sub)

                    # Computing Batch running loss and accuracy
                    y_hat = self.forward(x)
                    acc_t, loss_t = self.compute_metrics(y_hat, y)

                    ############
                    # Validation
                    ############
                    # Evaluate on one (random, since the loader shuffles) batch of the test set
                    self.eval()
                    x, y = next(iter(test_loader))
                    x = x.to(torch.cdouble).to(self._device)
                    y = y.to(torch.float).to(self._device)

                    y_hat = self.forward(x)
                    acc_v, loss_v = self.compute_metrics(y_hat, y)

                    # Reporting
                    self.report(
                        e_step,
                        acc_t,
                        loss_t,
                        acc_v,
                        loss_v,
                        trial=trial,
                        tracker=tracker,
                        trk_lst=trk_lst,
                    )

                    # Update the progress bar by 1 step after every batch
                    pbar.update(1)
                    pbar.set_postfix(acc_t=acc_t, loss_t=loss_t, acc_v=acc_v, loss_v=loss_v)

        # Return the log book of training for trackio
        return pd.DataFrame(trk_lst)

    def evaluate(self, test_loader):
        """
        Evaluate the model on a whole dataset.

        :param test_loader: Dataset loader for either training, validation or test

        :return: (accuracy, loss) averaged over all batches
        :rtype: tuple(float, float)
        """
        accuracy_v, loss_v = 0.0, 0.0
        # switch to evaluate mode
        self.eval()
        with torch.no_grad():
            with tqdm(
                test_loader, unit="batch", bar_format="{l_bar}{postfix}", leave=False
            ) as pbar:
                pbar.set_description("Evaluating")

                for batch, (x, y) in enumerate(pbar):
                    x = x.to(torch.cdouble).to(self._device)
                    y = y.to(torch.float).to(self._device)

                    # "Evaluation" step
                    y_hat = self.forward(x)

                    # Computing Batch running loss and accuracy (running average over batches)
                    accuracy, loss = self.compute_metrics(y_hat, y)
                    accuracy_v += accuracy / len(test_loader)
                    loss_v += loss / len(test_loader)

                    pbar.set_postfix(accuracy=accuracy, loss=loss)

        return accuracy_v, loss_v

    def compute_metrics(self, y_hat, y):
        """
        Compute accuracy and loss of a batch.

        :param y_hat: predictions, shape (batch_size, num_classes)
        :param y: one-hot targets, shape (batch_size, num_classes)
        :return: (accuracy, loss) of the batch. The accuracy is used for Optuna hyperparameter optimisation
        :rtype: tuple(float, float)
        """
        # Compute the score based on the prediction
        loss = self._lossfn(y_hat, y).detach().item()

        # A prediction is correct when the predicted class equals the target class
        correct_predictions = (y_hat.argmax(1) == y.argmax(1)).sum().item()

        total_predictions = y.size(0)
        accuracy = correct_predictions / total_predictions
        return accuracy, loss

    def report(self, e_step, acc_t, loss_t, acc_v, loss_v, trial=None, tracker=None, trk_lst=None):
        """Report with trackio and/or Optuna the accuracy and loss

        :param e_step: fractional epoch (x-axis of the logs)
        :param acc_t: training accuracy of the current batch
        :param loss_t: training loss of the current batch
        :param acc_v: validation accuracy of the current batch
        :param loss_v: validation loss of the current batch
        :param trial: Optuna trial object to report the validation accuracy, default to None
        :param tracker: trackio run used to log the metrics, default to None
        :param trk_lst: list in which one row per sub-network (weights, p0, pb) is appended

        :return: None
        :rtype: None
        """
        if tracker is not None:
            # Scalar metrics
            tracker.log(
                {
                    "epoch": e_step,
                    "train/accuracy": acc_t,
                    "train/loss": loss_t,
                    "val/accuracy": acc_v,
                    "val/loss": loss_v,
                }
            )
            # Snapshot of the state of each sub-network
            for k, network in enumerate(self._ddep_networks):
                with torch.no_grad():
                    raw_weights = network._weight.data

                    # Flatten the multi-dimensional layer weights into a 1D vector
                    np_weights = raw_weights.view(-1).cpu().numpy()

                # Add a single row representing this subnetwork's state at this epoch
                # (complex values are split into real and imaginary parts to be stored in parquet)
                trk_lst.append(
                    {
                        "epoch": e_step,
                        "subnetwork_id": k,
                        "weights_real": np_weights.real.tolist(),
                        "weights_imag": np_weights.imag.tolist(),
                    }
                )

        # Optuna reporting
        if trial is not None:
            trial.report(acc_v, e_step)

            # Handle pruning based on the intermediate value.
            if trial.should_prune():
                raise optuna.exceptions.TrialPruned()
