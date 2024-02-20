import os
import pickle

import matplotlib.pyplot as plt
import numpy as np
import torch
from jaxtyping import Float


class PODBasis:
    def __init__(self, snapshots=None, n_modes=None, threshold=None, path=None):

        if path is not None:
            self.load(path)
        else:
            if n_modes is None and threshold is None:
                raise ValueError(
                    "`n_modes` and `threshold` cannot simultaneously be None."
                )

            self.mean_field = snapshots.mean(axis=1).reshape(-1, 1)
            U, self.sigma, _ = np.linalg.svd(
                torch.Tensor(snapshots - self.mean_field), full_matrices=False
            )
            accuracy = 100 * np.cumsum(self.sigma) / self.sigma.sum()

            if n_modes is None:
                n_modes = np.where(accuracy > threshold)[0][0]
                self.n_modes = n_modes
                self.threshold = threshold

            else:
                self.n_modes = n_modes
                self.threshold = accuracy[n_modes - 1]

            self.modes = np.matrix(
                np.concatenate([self.mean_field.reshape(-1, 1), U[:, :n_modes]], axis=1)
            )

    def reduce(self, x: Float[np.double, "batch times features1 ..."]):
        if x.ndim == 1:
            centered_x = x - self.mean_field.reshape(-1)
        else:
            centered_x = x - self.mean_field[..., 0][None, None, ...]
        return np.einsum("mf, btf -> btm", self.modes[:, 1:].H, centered_x)

    def reduce_one_traj(self, x: Float[np.double, "times features1 ..."]):
        if x.ndim == 1:
            centered_x = x - self.mean_field.reshape(-1)
        else:
            centered_x = x - self.mean_field[..., 0][None, ...]
        return np.einsum("mf, tf -> tm", self.modes[:, 1:].H, centered_x)

    def reconstruct(self, z):
        return (
            np.einsum("mf, btf -> btm", self.modes[:, 1:], z)
            + self.mean_field[..., 0][None, None, ...]
        )

    def reduce_one_time_step(self, x: Float[np.double, "features1 ..."]):
        if x.ndim == 1:
            centered_x = x - self.mean_field.reshape(-1)
        else:
            centered_x = x - self.mean_field
        return self.modes[:, 1:].H @ centered_x

    def reconstruct_one_traj(self, z):
        return (
            np.einsum("tm, fm -> ft", self.modes[:, 1:], z)
            + self.mean_field[..., 0][None, ...]
        )

    def reconstruct_one_time_step(self, z):
        return (
            np.einsum("mf, tf -> tm", self.modes[:, 1:], z)
            + self.mean_field[..., 0][None, ...]
        )

    def save(self, path):
        dic = {
            "modes": self.modes,
            "n_modes": self.n_modes,
            "mean_field": self.mean_field,
        }
        with open(os.path.join(path, "POD_dict.npy"), "wb") as handle:
            pickle.dump(dic, handle, protocol=pickle.HIGHEST_PROTOCOL)

    def load(self, path):
        with open(os.path.join(path, "POD_dict.npy"), "rb") as handle:
            dic = pickle.load(handle)
        self.modes = dic["modes"]
        self.n_modes = dic["n_modes"]
        self.mean_field = dic["mean_field"]
        if isinstance(self.modes, np.ndarray):
            self.modes = np.matrix(self.modes)

    def plot_accuracy(self, ax=None):
        if ax is None:
            ax = plt.gca()
        plt.sca(ax)
        accuracy = 100 * np.cumsum(self.sigma) / self.sigma.sum()

        plt.xlabel("Number of modes")
        plt.ylabel("Reconstruction accuracy (%)")
        plt.semilogy(
            accuracy[:30], lw=3, label="Reconstruction accuracy", color="black"
        )
        plt.axvline(
            self.n_modes,
            label="{:.1f}% Threshold".format(self.threshold),
            linestyle="dotted",
            lw=3,
            color="black",
        )
        plt.legend()
