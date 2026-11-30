"""
End-to-end experiment pipeline, tracked with trackio.

Usage::

    config = {...}  # see the keys listed in TrackioPipeline's docstring
    with TrackioPipeline(config, device) as pipe:
        acc_v, loss_v = pipe.run()

Entering the ``with`` block starts a trackio run and prepares, in this order:
    1. the dataset  (re-used from a previous artifact if its metadata matches, otherwise generated),
    2. the system   (dipole geometry, same caching logic),
    3. the model    (MultiDDEP with its loss, optimizer and weight clipping).
``run()`` trains, evaluates and saves the model as an artifact. Leaving the block closes the run.
"""

import torch
from torch.optim import Adam

import trackio
import pandas as pd
import numpy as np

from .DDEP import MultiDDEP
from .dipole import CoupledDipole, generate_system
from .dataloaders import DataLoader

# Folder where the dataset/, system/ and model/ artifacts are written before being logged.
# NOTE: the sub-folders "dataset/", "system/" and "model/" must exist beforehand.
__artifacts_dir__ = "../notebooks/artifacts/"


class TrackioPipeline:
    """
    Experiment pipeline.

    Keys expected in ``config``:
        - "project", "group"                        : trackio project / group names (project also selects the dataset)
        - "shape_in", "shape_out", "num_classes"    : dataset and system sizes
        - "dipoles_spacing", "dipole_sigma"         : system geometry and positional disorder
        - "batch_size", "epochs", "lr"              : training hyperparameters
        - "encoding"                                : "tune" or "amplitude"
        - "snr_sigma"                               : measurement noise of the system
    """

    def __init__(self, config: dict = None, device: torch.device = torch.device("cpu")):
        """Initializes pipeline properties."""
        self.config = config
        self.device = device

    def __enter__(self):
        """Automatically triggers when starting the 'with' block."""
        # Start a trackio run for this experiment
        self.tracker = trackio.init(
            project=self.config["project"],
            group=self.config["group"],
            name=self.config["group"] + "-model",
            config=self.config,
            embed=False,
            auto_log_gpu=False,  # Disables automatic GPU tracking
            auto_log_cpu=False,  # Disables automatic CPU & RAM tracking
        )

        # Setup
        self.train_loader, self.test_loader = self.setup_dataset()
        self.cplDip = self.setup_system()
        self.model = self.setup_model()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Guarantees the experiment finishes cleanly."""
        self.tracker.finish()
        # Return False to let any runtime exceptions bubble up normally
        return False

    def run(self):
        """
        Train, evaluate and save the model.

        :return: (validation accuracy, validation loss) on the whole test set
        """
        # Generate weights training history and final evaluation metric
        weights_df = self.model.trainn(
            self.train_loader,
            self.test_loader,
            epochs=self.config["epochs"],
            trial=None,
            tracker=self.tracker,
        )

        acc_v, loss_v = self.model.evaluate(self.test_loader)

        # Save artifact (final metrics + references to the dataset and system artifacts used)
        artifact = trackio.Artifact(
            name=self.config["group"] + "-model",
            type="model",
            description="",
            metadata={
                "acc_v": acc_v,
                "loss_v": loss_v,
                "config": self.config,
                "dataset": self.dataset.qualified_name,
                "system": self.system.qualified_name,
            },
        )
        # The weight history is stored as a parquet file inside the model folder
        model_dir = __artifacts_dir__ + "model/"
        weights_df.to_parquet(model_dir + "weights.parquet", index=False)
        artifact.add_dir(model_dir)
        self.tracker.log_artifact(artifact)
        return acc_v, loss_v

    def setup_dataset(self):
        """
        Load the dataset artifact (or generate it) and wrap it into torch DataLoaders.

        :return: (train_loader, test_loader)
        """
        # Create config related to dataset creation
        metadata = {k: self.config[k] for k in ("shape_in", "shape_out", "num_classes")}

        # Try to load matching one or generate
        try:
            self.dataset = self.tracker.use_artifact(
                self.config["group"] + "-dataset:latest", type="dataset"
            )

            # Regenerate if the stored artifact was built with different settings
            if not (metadata.items() <= self.dataset.metadata.items()):
                raise Exception()

        except ValueError, Exception:
            print("No matching artifact found or pipeline changed. Generating dataset...")
            self.dataset = self.generate_dataset(metadata)

        # Retrieve the artifact (the datasets were saved as whole pickled Dataset objects)
        train_dataset = torch.load(
            self.dataset.download() + "/train_dataset.pt", weights_only=False
        )
        test_dataset = torch.load(self.dataset.download() + "/test_dataset.pt", weights_only=False)

        # drop_last=True keeps every batch at exactly batch_size, which the system requires
        # (CoupledDipole allocates its tensors for a fixed batch size).
        train_loader = torch.utils.data.DataLoader(
            train_dataset,
            batch_size=self.config["batch_size"],
            shuffle=True,
            drop_last=True,
            persistent_workers=True,
            num_workers=8,
        )
        test_loader = torch.utils.data.DataLoader(
            test_dataset,
            batch_size=self.config["batch_size"],
            shuffle=True,
            drop_last=True,
            persistent_workers=True,
            num_workers=8,
        )
        return train_loader, test_loader

    def setup_system(self):
        """
        Load the system artifact (or generate it) and build the CoupledDipole simulator.

        :return: CoupledDipole object
        """
        metadata = {
            k: self.config[k] for k in ("shape_in", "shape_out", "dipoles_spacing", "dipole_sigma")
        }
        # Try to load matching one or generate
        try:
            self.system = self.tracker.use_artifact(
                self.config["group"] + "-system:latest", type="system"
            )
            # Regenerate if the stored artifact was built with different settings
            if not (metadata.items() <= self.system.metadata.items()):
                raise Exception()

        except ValueError, Exception:
            print("No matching artifact found or pipeline changed. Generating system...")
            self.system = self.generate_system(metadata)

        # One row per dipole: position, role and frequency
        dipoles_df = pd.read_parquet(self.system.download() + "/system.parquet")

        # Create the system of Coupled Dipoles
        cplDip = CoupledDipole(
            dipoles_df=dipoles_df,
            batch_size=self.config["batch_size"],
            f=1,
            x=np.linspace(-16, 16, 256),
            y=np.linspace(-16, 16, 256),
            device=self.device,
            sigma=self.config["snr_sigma"],
        )
        return cplDip

    def setup_model(self):
        """
        Build the MultiDDEP model with its loss, optimizer and weight post-processing.

        :return: MultiDDEP object
        """

        # Loss, Optimizer and weights regularization functions
        def lossfn(y_hat, y):
            # Mean squared error between measured intensities and targets
            return torch.nn.MSELoss()(y_hat, y)
            # return torch.nn.CrossEntropyLoss()(y_hat, y)

        def optimizer(p):
            # Called once per sub-network with its parameters
            return Adam(params=p, lr=self.config["lr"])

        def weightfn(w):
            # Clip real and imaginary parts of the weights to [-4g, 4g] to keep them physical
            # return w.data
            return torch.clamp(
                w.data.real, min=-4 * self.cplDip.g, max=4 * self.cplDip.g
            ) + 1j * torch.clamp(w.data.imag, min=-4 * self.cplDip.g, max=4 * self.cplDip.g)

        # Declare Neural Network
        model = MultiDDEP(
            system=self.cplDip,
            encoding=self.config["encoding"],
            num_classes=self.config["num_classes"],
            lossfn=lossfn,
            optimizer=optimizer,
            weightfn=weightfn,
            device=self.device,
        )
        return model

    def generate_dataset(self, metadata):
        """
        Build the datasets, save them to disk and log them as a trackio artifact.

        :param metadata: settings stored with the artifact (used later to check it can be re-used)
        :return: the logged trackio Artifact
        """
        train_dataset, test_dataset = DataLoader(
            artifacts_dir=__artifacts_dir__, config=self.config
        )
        dataset = trackio.Artifact(
            name=self.config["group"] + "-dataset",
            type="dataset",
            description=self.config["group"] + " dataset",
            metadata=metadata,
        )
        # Extract and save the static underlying data arrays instead of pickling the object class
        # (in practice the whole Dataset objects are saved with torch.save)
        data_dir = __artifacts_dir__ + "dataset/"
        torch.save(train_dataset, data_dir + "train_dataset.pt")
        torch.save(test_dataset, data_dir + "test_dataset.pt")

        dataset.add_dir(data_dir)
        self.tracker.log_artifact(dataset)
        return dataset

    def generate_system(self, metadata):
        """
        Generate the dipole geometry, save it as parquet and log it as a trackio artifact.

        :param metadata: settings stored with the artifact (used later to check it can be re-used)
        :return: the logged trackio Artifact
        """
        dipoles_df = generate_system(self.config)
        system = trackio.Artifact(
            name=self.config["group"] + "-system",
            type="system",
            description="CSV files describing the frequency, position and type of the dipoles configuration.",
            metadata=metadata,
        )
        sys_dir = __artifacts_dir__ + "system/"
        dipoles_df.to_parquet(sys_dir + "system.parquet", index=False)
        system.add_dir(sys_dir)
        self.tracker.log_artifact(system)
        return system
