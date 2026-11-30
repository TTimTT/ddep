# DDEP — Dipole-Driven Equilibrium Propagation

DDEP trains a **physical system of coupled resonant dipoles** to perform classification, using
[Equilibrium Propagation](https://arxiv.org/abs/1602.05179) (Scellier & Bengio, 2017) instead of
backpropagation.

The "neurons" are point-like dipoles that scatter an electromagnetic field and interact through the
2D free-space Green's function. The "weights" are the inverse polarizabilities (resonance detunings)
of the dipoles. Training only requires two physical "experiments" per step — a free phase and a
nudged phase — and a purely local update rule, so in principle the same procedure could run on real
hardware.

The library includes a simulator of the system (Coupled Dipole Method), the
learning algorithm, dataset loaders (MNIST, Fashion-MNIST), an experiment pipeline tracked with
[trackio](https://github.com/gradio-app/trackio), and Plotly tools to monitor training and inspect
the learned weights.

## How it works

### The physical system

For a system of N dipoles, the dipole moments `p` are the solution of the linear system

```
M p = E        with   M = diag(a) + G
```
| Symbol | Size  | Meaning |
|--------|-------|---------|
| `E`    | N     | External field driving each dipole |
| `a`    | N     | Inverse polarizability of each dipole: detuning (real part) and losses (imaginary part). **This is what is learned.** |
| `G`    | N × N | Coupling matrix, `G[i, j] = 1j · g · H₀⁽²⁾(k · ‖rᵢ − rⱼ‖)`, with `H₀⁽²⁾` the Hankel function of the second kind (2D Green's function). `G[i, i] = 0`. |

Units are normalised (`c₀ = ε₀ = 1`). An optional uniform measurement noise of amplitude `sigma` can
be added to the computed dipole moments.

Every dipole has a role:

| State       | Role |
|-------------|------|
| `emitter`   | Receives the input data (input layer) |
| `receiver`  | Where the output intensity `|p|²` is measured (output layer) |
| `parameter` | Hidden, trainable dipoles |
| `obstacle`  | Fixed scatterers, not trainable (e.g. a cavity wall) |

### One training step

1. **Free phase** — the input is encoded into the system and the equilibrium `p₀` is computed.
2. **Nudging** — the loss is evaluated on the receivers; its derivative with respect to the dipole
   moments gives a field that pushes the output towards the target.
3. **Nudged phase** — this field is injected back from the receivers and the new moments `p_β` are
   computed.
4. **Local update** — the gradient for each dipole is `2 · Re(p₀ · p_β)`.

Because the system is reciprocal (`G` is symmetric), these two phases give the exact gradient
without backpropagating through the matrix inversion. Emitters and obstacles are frozen; parameters
and receivers are trained.

## Installation

The project targets **Python 3.14** and is managed with [uv](https://docs.astral.sh/uv/).

```bash
git clone <repository-url> ddep
cd ddep
uv sync                 # installs the package and its dependencies
uv sync --group dev     # optional: ruff, ty, nbconvert
```

The notebooks expect a Jupyter kernel named `ddep`:

```bash
uv run python -m ipykernel install --user --name ddep --display-name DDEP
uv run jupyter lab
```

A CUDA GPU is used automatically when available; otherwise everything runs on the CPU.

## Quick start

The simplest entry point is `TrackioPipeline`, which builds the dataset, the dipole system and the
model, trains it, evaluates it and logs everything to trackio:

```python
import torch
import ddep

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

config = {
    "project": "DDEP-MNIST",     # "DDEP-XOR", "DDEP-MNIST" or "DDEP-FASHION"
    "group": "baseline-study",
    "encoding": "tune",          # "tune" or "amplitude"
    "shape_in": [14, 14],        # input images are resized to this shape
    "shape_out": [14, 14],       # size of the emitter grid
    "num_classes": 10,
    "dipoles_spacing": 0.75,
    "dipole_sigma": 0.0,         # random positional disorder of the dipoles
    "snr_sigma": 0.0,            # measurement noise
    "lr": 0.034,
    "batch_size": 128,
    "epochs": 3,
}

with ddep.TrackioPipeline(config=config, device=device) as pipeline:
    acc_v, loss_v = pipeline.run()

print(f"Validation accuracy: {acc_v:.3f}")
```

Then open the trackio dashboard to browse the runs:

```bash
uv run trackio show
```

### Artifacts and caching

The pipeline stores three kinds of trackio artifacts, written under `notebooks/artifacts/`:

- **dataset** — the pickled train and test datasets,
- **system** — `system.parquet`, one row per dipole (position, role, frequency),
- **model** — final metrics, references to the dataset and system used, and `weights.parquet`, the
  history of every sub-network's weights during training.

On each run, the latest dataset and system artifacts of the group are re-used if their metadata
matches the current configuration; otherwise they are regenerated. The sub-folders `dataset/`,
`system/` and `model/` must exist inside the artifacts folder before the first run:

```bash
mkdir -p notebooks/artifacts/{dataset,system,model}
```

## Hyperparameter studies

`DDEP-Optuna.py` runs a grid search with [Optuna](https://optuna.org/) over the positional disorder
(`dipole_sigma`) and the measurement noise (`snr_sigma`) on MNIST, to study the robustness of the
trained system. Each trial goes through `TrackioPipeline`, so all runs appear in the trackio
dashboard, and unpromising trials can be pruned from the per-batch validation accuracy.

```bash
uv run python DDEP-Optuna.py
```

## Reference



## Author

Tim Tuuva — [tim.tuuva@epfl.ch](mailto:tim.tuuva@epfl.ch)
Romain Fleury — [romain.fleury@epfl.ch](mailto:romain.fleury@epfl.ch)

## License

Released under the GNU General Public License v3.0. See [LICENSE](LICENSE).
