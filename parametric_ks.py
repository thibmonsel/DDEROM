import numpy as np
import torch
from scipy.integrate import solve_ivp
from tqdm import tqdm

from fd_operators import fd_advection, fd_laplacian, fd_laplacian_squared


def to_tensor(array):
    tens = torch.tensor(array)
    if torch.is_complex(tens):
        return tens.to(torch.cfloat)
    else:
        return tens.to(torch.get_default_dtype())


class ParametricKS:
    """ParametricKS system"""

    def __init__(self, L: float = 22, N: int = 128, nu: float = 1.0):
        self.L = L  # domain spatial length
        self.N = N  # discretization points in spatial domain
        self.nu = 1  # viscosity of KS equation
        self.xs = np.linspace(0, self.L, self.N)  # discretized spatial domain
        self.dx = self.xs[1] - self.xs[0]
        self.k = 2 * np.pi * np.fft.rfftfreq(N, d=L / N)
        self.l_op, self.nl_op = self.get_fd_operators()
        # Assembles the finite difference tensors for model order reduction

    def generate_u0_val(self):
        u0_val = np.zeros((self.N // 2 + 1))
        u0_val[:4] = np.random.uniform(
            low=-1.0,
            high=1.0,
            size=(4,),
        )
        u0_val = np.fft.irfft(u0_val, axis=-1)
        return u0_val

    def vector_field(self, t, u):
        u_hat = np.fft.rfft(u)
        rhs_freq = (
            self.k**2 - self.nu * self.k**4
        ) * u_hat - 1 / 2 * 1j * self.k * np.fft.rfft(u**2)
        return np.fft.irfft(rhs_freq)

    def generate_trajectories(self, dataset_size, ts):
        sol = np.empty((dataset_size, len(ts), self.xs.shape[0]))
        for i in tqdm(range(dataset_size)):
            u0_val = self.generate_u0_val()
            sol[i] = solve_ivp(
                self.vector_field, (ts[0], ts[-1]), u0_val, t_eval=ts, method="Radau"
            ).y.T
        return sol

    def get_fd_operators(self):
        ### getting fd linear and non linear operators for KS system
        return -fd_laplacian(self.N, self.dx) - fd_laplacian_squared(
            self.N, self.dx
        ), -fd_advection(self.N, self.dx)
