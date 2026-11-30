import warnings
import numpy as np

import optuna
import contextlib

import ddep
import torch

from multiprocessing import freeze_support

if __name__ == "__main__":
    freeze_support()

    # Select GPU as device if possible
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    warnings.filterwarnings("error")

    def objective(trial):

        config = {
            "project": "DDEP-MNIST",
            "group": "snr-study",
            "encoding": "tune",
            "shape_in": [14, 14],
            "shape_out": [14, 14],
            "num_classes": 10,
            "dipoles_spacing": 0.75,
            "dipole_sigma": trial.suggest_float("dipole_sigma", 0, 0.1),
            "snr_sigma": trial.suggest_float("snr_sigma", 0, 0.1),
            "lr": 0.03353305899702696,
            "batch_size": 32,
            "epochs": 2,
        }

        with contextlib.redirect_stdout(None):
            with ddep.TrackioPipeline(config=config, device=device) as pipeline:
                acc_v, loss_v = pipeline.run()

        return acc_v

    search_space = {
        "dipole_sigma": np.insert(arr=np.logspace(-4, -1, 4), obj=[0], values=0, axis=0).tolist(),
        "snr_sigma": np.insert(arr=np.logspace(-4, -1, 4), obj=[0], values=0, axis=0).tolist(),
    }

    n_trials = 1
    for values in search_space.values():
        n_trials *= len(values)

    print("total_combinations:", n_trials)
    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.GridSampler(search_space)
    )
    study.optimize(
        objective, gc_after_trial=True, show_progress_bar=True, n_jobs=1, n_trials=n_trials
    )
