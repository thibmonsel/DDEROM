import os
import pickle

import matplotlib.pyplot as plt
import numpy as np
from jaxtyping import Float
from scipy.integrate import solve_ivp
from tqdm import tqdm

from parametric_ks import to_tensor
from pod_basis import PODBasis
from torchdde import RK2, RK4


class QuadraticGalerkinROM:
    def __init__(self, pod_basis: PODBasis, parametric_model):
        self.pod_basis = pod_basis
        self.linear_proj_op, self.nl_proj_op = self.get_projected_operators(
            parametric_model
        )

    @property
    def n_modes(self):
        return self.pod_basis.n_modes

    def __call__(self, t: float, z: Float[np.double, "features1 ..."], args):
        return self.linear_part(z) + self.nl_part(z)

    def get_z_exp(self, z):
        """Add a column of ones to the input z, ie. to the POD modes [1 alpha]"""
        z_exp = np.concatenate([np.ones((z.shape[0], 1)), z], axis=1)
        return z_exp

    def linear_part(self, z):
        z_exp = self.get_z_exp(z)
        ret = np.matmul(self.linear_proj_op, z_exp.T).T
        return ret

    def nl_part(self, z):
        z_exp = self.get_z_exp(z)
        r = np.einsum("lij,bj->bli", self.nl_proj_op, z_exp)
        nl_part = np.einsum("bil,bi->bl", r, z_exp)
        return nl_part

    def get_projected_operators(self, parametric_model):
        # Creating operator L^{\tilda} and Q of Eq (8)
        # from https://www.sciencedirect.com/science/article/abs/pii/S0021999120301765
        l_op_proj = (
            self.pod_basis.modes[:, 1:].T @ parametric_model.l_op @ self.pod_basis.modes
        )
        # computing Q^\{tilda} @ [mean V]
        op = np.einsum("lij,jk->lik", parametric_model.nl_op, self.pod_basis.modes)
        # computing [mean V] T @ Q^\{tilda} @ [mean V]
        # nl_op_proj = np.einsum("jli,jk->kli", op, self.pod_basis.modes)
        nl_op_proj = np.einsum("ij,ikl->jkl", self.pod_basis.modes, op)
        nl_op_proj = np.einsum("lji,jk->lki", nl_op_proj, self.pod_basis.modes[:, 1:])
        return l_op_proj, nl_op_proj
