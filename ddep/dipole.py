"""
Physical simulator of the DDEP library.

This module implements a 2D Coupled Dipole Method (CDM): a set of point-like resonant dipoles
that scatter an incoming field and interact with each other through the 2D Green's function.

For N dipoles, the dipole moments ``p`` (called "polarizations" in the code) are the solution of
the linear system::

    M p = E          with   M = diag(a) + G

where
    - ``E`` (size N)       is the external (driving) field applied on each dipole,
    - ``a`` (size N)       is the inverse polarizability of each dipole (``a_vec`` in the code),
                           i.e. its "detuning" (real part) and its losses (imaginary part),
    - ``G`` (size N x N)   is the coupling matrix: G[i, j] = 1j * g * H0^(2)(k * |r_i - r_j|),
                           with H0^(2) the Hankel function of the second kind of order 0
                           (the 2D free-space Green's function). G[i, i] = 0.

The diagonal ``a`` is what is learned during training: changing the resonance of a dipole changes
how the field propagates through the system, exactly like changing the weights of a neural network.

Each dipole has a "state" (role) in the system:
    - "emitter"   : receives the input data (input layer),
    - "receiver"  : where the output is measured (output layer),
    - "parameter" : trainable dipoles (hidden "weights"),
    - "obstacle"  : fixed scatterers, not trainable (e.g. a cavity wall).
"""

import torch
import numpy as np
import pandas as pd
from scipy.special import hankel2
from scipy.linalg import circulant


# Physical Parameters (normalised units: c0 = eps0 = 1)
__c0__ = 1  # 299792458 # [m/s]   Speed of light
__eps0__ = 1  # 8.854e-12 # [F/m]  Vacuum permittivity

# dipoles
__q0__ = 1  # 0.5 # Quality factor?   Normalisation factor of the dipole resonance
__gammaL__ = 0.01  # Loss              Extra (non-radiative) loss added to each dipole

# Plotting
__fontsize__ = 12


class Dipole:
    """
    Dipole class for defining a single dipole object (position, resonance frequency and role).
    """

    def __init__(self, r, state, f=1e9):
        """
        Description
        :param r: Array containing the position in 2D of the dipole [x, y]
        :param state: String value defining whether the dipole is a [emitter, receiver, parameter, obstacle]
        :param f: Working (resonance) frequency of the dipole, default to 1GHz

        :return: Instance of a Dipole object
        :rtype: Dipole
        """
        # 2D position of the dipole
        self.x = r[0]
        self.y = r[1]

        # Resonance frequency, angular frequency and wavenumber of the dipole
        self.f = f
        self.omega = 2 * np.pi * self.f  # dipole Frequency
        self.k = self.omega / __c0__

        # Role of the dipole in the system: "emitter", "receiver", "parameter" or "obstacle"
        self.state = state  # Analog to trainable


class CoupledDipole:
    """
    Coupled Dipole class for simulation using analytical equation.

    Holds the full system (all dipoles), builds the interaction matrix ``M = diag(a_vec) + G``
    and solves ``M p = E`` when called.

    Main attributes:
        - ``dipoles``    : list of Dipole objects,
        - ``a_vec``      : (batch_size, N) complex tensor, diagonal of M (one copy per batch sample),
        - ``G``          : (N, N) complex tensor, coupling matrix between dipoles,
        - ``p``          : (batch_size, N) complex tensor, last computed dipole moments,
        - ``g``          : coupling constant k^2 / (4 eps0),
        - ``sigma``      : amplitude of the measurement noise added to ``p``.
    """

    def __init__(
        self,
        dipoles_df,
        batch_size=1,
        f=1e9,
        x=np.linspace(-1, 1, 200),
        y=np.linspace(-1, 1, 200),
        device=torch.device("cpu"),
        sigma=0.0,
    ):
        """
        Description
        :param dipoles_df: pandas DataFrame with one row per dipole and the columns
                           "r" ([x, y] position), "state" (role) and "f" (resonance frequency).
                           It is typically produced by ``generate_system``.
        :param batch_size: number of samples processed in parallel (one copy of a_vec per sample)
        :param f: value of the working frequency, default to 1 GHz
        :param x: grid along x for field plotting (currently not stored nor used by __init__)
        :param y: grid along y for field plotting (currently not stored nor used by __init__)
        :param device: torch device where the tensors are allocated
        :param sigma: amplitude of the uniform noise added to the measured dipole moments

        :return: Instance of a CoupledDipole object
        :rtype: CoupledDipole

        """
        # Build one Dipole object per row of the DataFrame (columns map to Dipole's arguments)
        self.dipoles = [Dipole(**row) for row in dipoles_df.to_dict("records")]
        self.device = device
        self.batch_size = batch_size

        # Physical parameters proper to the simulation
        self.f = f
        self.omega = 2 * torch.pi * self.f  # working Frequency
        self.k = self.omega / __c0__  # working wavenumber
        self.g = self.k**2 / (4 * __eps0__)  # coupling constant of the 2D Green's function
        self.sigma = sigma  # measurement noise amplitude

        # Dipole moments, one row per batch sample (filled when the system is called)
        self.p = torch.zeros(batch_size, len(self.dipoles), device=device)
        # Initialize matrix (a_vec and G)
        self.initM()

    def __call__(self, E):
        """
        Solve the coupled dipole equations ``(diag(a_vec) + G) p = E``.

        :param E: (batch_size, N) complex tensor, external field applied on each dipole
        :return: (batch_size, N) complex tensor, the (noisy) dipole moments p
        :rtype: torch.Tensor
        """
        # Set the input state from Eext vectors
        # Recompute the diagonal element of the M matrix
        # Compute the polarizability
        # M = (a^-1 - G)
        # E_hat = torch.fft.fft(E)
        # a_hat = torch.fft.fft(self.a_vec)
        # p_hat = E_hat / (a_hat + self.G_vec)
        # p_hat = E_hat / self.G_vec
        # self.p = torch.fft.ifft(p_hat)
        # (The lines above are an older FFT/circulant approximation, kept for reference.)

        # Build the (batch_size, N, N) interaction matrix: a_vec on the diagonal, couplings off-diagonal
        M = torch.diag_embed(self.a_vec) + self.G
        # Exact solve of M p = E for every sample of the batch
        p = torch.linalg.solve(M, E)

        # Measurement noise: uniform in [-sigma/2, sigma/2] on both real and imaginary parts
        noise = (
            (
                torch.rand(p.size(), device=self.device)
                + 1j * torch.rand(p.size(), device=self.device)
            )
            - (1 + 1j) / 2
        ) * self.sigma

        # Return the mesured polarizability
        self.p = p + noise
        return self.p

    def initM(self):
        """
        Build the \\alpha vector (diagonal of M, storing the dipoles inverse polarizability)
        and the coupling matrix G (off-diagonal of M).
        :return: None
        :rtype: None
        """
        # a_vec: diagonal of M, one copy per batch sample (so each sample can have its own input encoding)
        self.a_vec = torch.zeros(
            self.batch_size, len(self.dipoles), dtype=torch.cdouble, device=self.device
        )
        # g_vec: couplings between dipole 0 and all others (only used for the circulant/FFT approximation)
        self.g_vec = torch.zeros(len(self.dipoles), dtype=torch.cdouble, device=self.device)
        # G: full N x N coupling matrix
        self.G = torch.zeros(
            len(self.dipoles), len(self.dipoles), dtype=torch.cdouble, device=self.device
        )

        # Diagonal element of the M matrix to update the inputs and weights
        #   real part : detuning between the dipole resonance and the working frequency (omega_i^2 - omega^2)
        #   imag part : radiative loss (g) plus extra loss (gammaL)
        # When all dipoles resonate at the working frequency, the real part is 0.
        for i, dipole_i in enumerate(self.dipoles):
            self.a_vec[:, i] = (dipole_i.omega**2 - self.omega**2) / __q0__**2 + 1j * self.g * (
                1 + __gammaL__
            ) / __q0__**2

        # Off-diagonal element to be computed only once and transformed into the Fourier basis for fast computation
        # G[i, j] = 1j * g * H0^(2)(k * distance(i, j)) : field radiated by dipole j at the position of dipole i
        for i, dipole_i in enumerate(self.dipoles):
            # We only need to compute this once at initialization!
            xi, yi = dipole_i.x, dipole_i.y
            for j, dipole_j in enumerate(self.dipoles):
                if j != i:  # no self-interaction (the Hankel function diverges at distance 0)
                    xj, yj = dipole_j.x, dipole_j.y
                    try:
                        self.G[i, j] = (
                            1j
                            * self.g
                            * hankel2(0, self.k * np.sqrt((xj - xi) ** 2 + (yj - yi) ** 2))
                        )
                    # NOTE: warnings are not raised as exceptions by default, so this branch only
                    #       triggers if warnings are turned into errors (e.g. two dipoles at the same place).
                    except RuntimeWarning:
                        print("xi, yi", xi, yi)
                        print("yj, yj", yj, yj)

        # Off-diagonal element to be computed only once and transformed into the Fourier basis for fast computation
        # (Circulant approximation: couplings are measured from dipole 0 only. Not used by __call__ anymore.)
        x0, y0 = self.dipoles[0].x, self.dipoles[0].y
        for i, dipole_i in enumerate(self.dipoles):
            if i != 0:
                xi, yi = dipole_i.x, dipole_i.y
                self.g_vec[i] = (
                    1j * self.g * hankel2(0, self.k * np.sqrt((xi - x0) ** 2 + (yi - y0) ** 2))
                )

        # Fourier transform of the coupling vector and its circulant matrix (kept for the FFT approach)
        self.G_vec = torch.fft.fft(self.g_vec)
        self.Gg = torch.from_numpy(circulant(self.g_vec.cpu()))

    def getp(self):
        """
        Return the dipole moments (polarization) computed by the last call of the system.
        :return: (batch_size, N) complex tensor
        :rtype: torch.Tensor
        """
        return self.p

    def computeE(self, x, y, batch_id=0):
        """
        Compute the global Field E radiated by all the dipoles on a 2D grid.

        :param x: 1D array of x coordinates of the grid
        :param y: 1D array of y coordinates of the grid
        :param batch_id: which sample of the batch to use
        :return: (len(x), len(y)) complex numpy array, total field E(x, y) = sum_i p_i * G_i(x, y)
        :rtype: np.ndarray
        """
        X, Y = np.meshgrid(x, y, indexing="ij")
        # Green's function of each dipole evaluated on the whole grid
        Greenf = np.zeros((len(self.dipoles), len(x), len(y)), dtype=np.complex128)

        E = 0
        for i, dipole_i in enumerate(self.dipoles):
            xi, yi = dipole_i.x, dipole_i.y
            Greenf[i, :, :] = (
                1j * self.g * hankel2(0, self.k * np.sqrt((X - xi) ** 2 + (Y - yi) ** 2))
            )
            # Update the E field given the variable p_i and static Einc and Green function
            E += self.p[batch_id, i].cpu().numpy() * Greenf[i, :, :]
        return E

    def update_figure(self, batch_id=0, phase=False):
        """
        Callback to update the field figure (heatmap of E and colour of the dipoles).
        :return: None
        :rtype: None
        """
        E = self.computeE(batch_id=batch_id)
        field = self.plot_metric(E, phase=phase)

        # Update heatmap
        self.figureE.data[0].z = field
        # If the figure also shows the dipoles, colour them by their normalised detuning
        if len(self.figureE.data) > 1:
            self.figureE.data[1].marker.color = self.a_vec[batch_id].real.cpu().numpy() / (
                self.g + __gammaL__
            )

    def plot_metric(self, x, phase=False):
        """
        Convert a complex field into a quantity to plot.

        :param x: complex field (numpy array)
        :param phase: if True return the phase, otherwise the normalised amplitude
        :return: transposed real array ready for a heatmap
        """
        if phase:
            field = np.angle(x).mT
        else:
            # Amplitude normalised by its maximum (small offsets avoid division by zero)
            field = np.abs(x).mT
            field = (0.00001 + field) / (0.0001 + field.max())

        return field


def generate_system(config):
    """
    Generate the geometry of the dipole system for a given project.

    :param config: experiment dictionary. Keys used: "project", "dipole_sigma" and, for the image
                   projects, "dipoles_spacing" and "shape_out".
    :return: pandas DataFrame with the columns "r" ([x, y]), "state" and "f", ready for CoupledDipole
    :rtype: pd.DataFrame
    """

    ####################################
    if config["project"] == "DDEP-XOR":
        # XOR system:
        #   - 2 emitters on the left  (x = -1), one per input bit,
        #   - 2 receivers on the right (x = +1), one per output class,
        #   - a 3 x 9 grid of trainable "parameter" dipoles in between,
        #   - a square "cage" of fixed obstacles at +/- bd closing the system.
        X, Y = np.meshgrid(np.linspace(-0.5, 0.5, 3), np.linspace(-1.5, 1.5, 9))
        R = np.vstack([X.ravel(), Y.ravel()]).T  # (27, 2) positions of the parameter dipoles
        bd = 2.4  # half-size of the obstacle cage
        dipoles_lst = (
            [Dipole(r=np.array([-1, 0.25]), f=1, state="emitter")]
            + [Dipole(r=np.array([-1, -0.25]), f=1, state="emitter")]
            + [Dipole(r=np.array([1, 0.25]), f=1, state="receiver")]
            + [Dipole(r=np.array([1, -0.25]), f=1, state="receiver")]
            + [Dipole(r=r, f=1, state="parameter") for r in R]
            # Left wall
            + [
                Dipole(r=np.array([-bd, y]), f=1, state="obstacle")
                for y in np.linspace(-bd, bd, 10)
            ]
            # Right wall
            + [Dipole(r=np.array([bd, y]), f=1, state="obstacle") for y in np.linspace(-bd, bd, 10)]
            # Bottom wall (corners removed, they already belong to the side walls)
            + [
                Dipole(r=np.array([x, -bd]), f=1, state="obstacle")
                for x in np.linspace(-bd, bd, 10)[1:-1]
            ]
            # Top wall (corners removed)
            + [
                Dipole(r=np.array([x, bd]), f=1, state="obstacle")
                for x in np.linspace(-bd, bd, 10)[1:-1]
            ]
        )

    else:
        # Image system (MNIST / Fashion-MNIST):
        #   - 2 receivers at (-spacing, 0) and (+spacing, 0),
        #   - a shape_out[0] x shape_out[0] grid of emitters (one per input pixel), step 2*spacing,
        #   - a finer (2*shape_out[0]+1)^2 grid of parameter dipoles, step spacing, from which the
        #     positions already used by emitters and receivers are removed.

        # Position on receiver dipoles
        Rx = np.array([[-config["dipoles_spacing"] * 1, 0], [config["dipoles_spacing"] * 1, 0]])

        # Declare a grid of Dipoles emitters
        x = np.linspace(
            -config["dipoles_spacing"] * config["shape_out"][0] + config["dipoles_spacing"],
            config["dipoles_spacing"] * config["shape_out"][0] - config["dipoles_spacing"],
            config["shape_out"][0],
            endpoint=True,
        )
        X, Y = np.meshgrid(x, x)
        Re = np.vstack([X.ravel(), Y.ravel()]).T  # (shape_out[0]^2, 2) emitter positions

        # Parameters dipoles
        x = np.linspace(
            -config["dipoles_spacing"] * (config["shape_out"][0] + 0),
            config["dipoles_spacing"] * (config["shape_out"][0] + 0),
            2 * (config["shape_out"][0]) + 1,
            endpoint=True,
        )
        X, Y = np.meshgrid(x, x)
        Rp = np.vstack([X.ravel(), Y.ravel()]).T  # candidate parameter positions

        # Remove Emitter points (a parameter dipole cannot sit on top of an emitter)
        mask = ~(Rp[:, None, :] == Re).all(axis=-1).any(axis=-1)
        Rp = Rp[mask]

        # Remove Receiver points
        mask = ~(Rp[:, None, :] == Rx).all(axis=-1).any(axis=-1)
        Rp = Rp[mask]

        # Order in the system: receivers first, then parameters, then emitters
        dipoles_lst = (
            [Dipole(r=r, f=1, state="receiver") for r in Rx]
            + [Dipole(r=r, f=1, state="parameter") for r in Rp]
            + [Dipole(r=r, f=1, state="emitter") for r in Re]
        )
    ######################################
    # Add some disorder: random uniform shift in [-dipole_sigma, dipole_sigma] on x and y
    # (obstacles stay perfectly in place)
    for dipole in dipoles_lst:
        if dipole.state != "obstacle":
            dipole.x += np.random.uniform(-config["dipole_sigma"], config["dipole_sigma"], 1)[0]
            dipole.y += np.random.uniform(-config["dipole_sigma"], config["dipole_sigma"], 1)[0]

    # Create a system architecture configuration (one row per dipole, consumed by CoupledDipole)
    return pd.DataFrame(
        [{"r": [d.x.item(), d.y.item()], "state": d.state, "f": d.f} for d in dipoles_lst]
    )
