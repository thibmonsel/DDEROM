import torch
import torch.nn as nn
from torchvision.ops import MLP


def to_tensor(array):
    tens = torch.tensor(array)
    if torch.is_complex(tens):
        return tens.to(torch.cfloat)
    else:
        return tens.to(torch.get_default_dtype())


class NODE(nn.Module):
    def __init__(self, in_size, out_size, width_size, depth, activation=nn.ReLU):
        super().__init__()
        self.mlp = MLP(
            in_size,
            hidden_channels=depth * [width_size] + [out_size],
            activation_layer=activation,
        )

    def forward(self, t, z, args):
        return self.mlp(z)


class NDDE(nn.Module):
    def __init__(
        self,
        delays,
        in_size,
        out_size,
        width_size,
        depth,
        activation=nn.ReLU,
    ):
        super().__init__()
        self.in_dim = in_size * (1 + len(delays))
        self.delays = torch.nn.Parameter(delays)
        self.mlp = MLP(
            self.in_dim,
            hidden_channels=depth * [width_size] + [out_size],
            activation_layer=activation,
        )

    def forward(self, t, z, args, *, history):
        inp = torch.cat([z, *history], dim=-1)
        return self.mlp(inp)


class DDEROM(nn.Module):
    def __init__(
        self,
        delays,
        modes,
        rom,
        in_size,
        out_size,
        width_size,
        depth,
        activation=nn.ReLU,
    ):
        super().__init__()
        self.in_dim = in_size * (1 + len(delays))
        self.delays = torch.nn.Parameter(delays)
        self.residual = MLP(
            self.in_dim,
            hidden_channels=depth * [width_size] + [out_size],
            activation_layer=activation,
        )
        self.rom = rom
        self.linear = nn.parameter.Parameter(
            to_tensor(rom.linear_proj_op), requires_grad=False
        )
        self.nl = nn.parameter.Parameter(to_tensor(rom.nl_proj_op), requires_grad=False)
        self.modes = modes

    def forward(self, t, z, args, *, history):
        return (
            self.residual(torch.cat([z, *history], dim=-1))
            + self.linear_part(z)
            + self.nl_part(z)
        )

    def get_z_exp(self, z):
        return torch.cat([torch.ones((z.shape[0], 1)).to(z.device, z.dtype), z], axis=1)

    def linear_part(self, z):
        z_exp = self.get_z_exp(z)
        ret = torch.matmul(self.linear, z_exp.T).T
        return ret

    def nl_part(self, z):
        z_exp = self.get_z_exp(z)
        r = torch.einsum("lij,bj->bli", self.nl, z_exp)
        nl_part = torch.einsum("bil,bi->bl", r, z_exp)
        return nl_part

    def call_rom(self, t, z, args):
        ret = self.linear_part(z) + self.nl_part(z)
        return ret


class iLEDROM(nn.Module):
    def __init__(
        self,
        delays,
        in_size,
        out_size,
        width_size,
        depth,
        activation=nn.ReLU,
    ):
        super().__init__()
        self.in_dim = in_size * (1 + len(delays))
        self.delays = torch.nn.Parameter(delays)
        self.residual = MLP(
            self.in_dim,
            hidden_channels=depth * [width_size] + [out_size],
            activation_layer=activation,
        )

        self.linear = nn.Linear(in_size, in_size, bias=False)

    def forward(self, t, z, args, *, history):
        return self.residual(torch.cat([z, *history], dim=-1)) + self.linear(z)
