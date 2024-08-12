import torch
import torch.nn as nn
from torchvision.ops import MLP
from collections import OrderedDict
import torch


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


class ConvNDDE(nn.Module):
    def __init__(
        self,
        delays,
        in_size,
        out_size,
        depth,
        activation=nn.ReLU,
    ):
        super().__init__()
        self.in_dim = in_size * (1 + len(delays))
        seq = [nn.Conv1d(1 + len(delays), 32, 3, padding=1), activation()]
        for i in range(depth - 1):
            seq.append(nn.Conv1d(32, 32, 3, padding=1))
            seq.append(activation())
        seq.append(nn.Flatten())
        seq.append(nn.Linear(32 * in_size, 32 * in_size // 2))
        seq.append(activation())
        seq.append(nn.Linear(32 * in_size // 2, out_size))
        self.conv = nn.Sequential(*seq)

    def forward(self, x):
        return self.conv(x)


class ConvDDEROM(nn.Module):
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
        self.conv = ConvNDDE(self.delays, in_size, out_size, depth, activation)
        self.rom = rom
        self.linear = nn.parameter.Parameter(
            to_tensor(rom.linear_proj_op), requires_grad=False
        )
        self.nl = nn.parameter.Parameter(to_tensor(rom.nl_proj_op), requires_grad=False)
        self.modes = modes

    def forward(self, t, z, args, *, history):
        return (
            self.conv(torch.stack([z, *history], dim=-1).permute(0, 2, 1))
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


class DDE_DMDROM(nn.Module):
    def __init__(
        self,
        delays,
        dmd,
        in_size,
        out_size,
        width_size,
        depth,
        dt,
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
        self.dmd = dmd
        self.dt = dt
        aux = torch.linalg.multi_dot(
            [
                to_tensor(self.dmd.modes),
                to_tensor(torch.diag(torch.log(to_tensor(self.dmd.eigs))) / self.dt),
                torch.linalg.pinv(to_tensor(self.dmd.modes)),
            ]
        ).real 
        self.aux = aux.to(self.delays.device, self.delays.dtype)

    def forward(self, t, z, args, *, history):
        return self.residual(torch.cat([z, *history], dim=-1)) + self.batch_eval(z)

    def batch_eval(self, z):
        """X_batch to one time step corresponds to [N, #features]"""
        
        return torch.einsum("ij,jb->bi", self.aux, z.T)

class ODE_DMDROM(nn.Module):
    def __init__(
        self,
        dmd,
        in_size,
        out_size,
        width_size,
        depth,
        dt,
        activation=nn.ReLU,
    ):
        super().__init__()
        self.residual = MLP(
            in_size,
            hidden_channels=depth * [width_size] + [out_size],
            activation_layer=activation,
        )
        self.dt = dt
        self.A = torch.linalg.multi_dot(
            [
                torch.tensor(dmd.modes, device=dt.device),
                torch.diag(torch.log(torch.tensor(dmd.eigs, device=dt.device)))
                / self.dt,
                torch.linalg.pinv(torch.tensor(dmd.modes, device=dt.device)),
            ]
        )
        self.A = self.A.to(dt.device, dt.dtype)
        # self.register_buffer('A', self.A)

    def forward(self, t, z, args):
        return self.batch_eval(z) + self.residual(z)

    def batch_eval(self, z):
        """X_batch to one time step corresponds to [N, #features]"""
        return torch.einsum("ij,jb->bi", self.A, z.T)

class ConvNet(nn.Module):
    def __init__(self, data_size, mem_channel_size, depth=2, activation=nn.ReLU):
        super().__init__()
        self.data_size = data_size
        layers = [
            nn.Conv2d(1 + mem_channel_size, 5 * mem_channel_size - 1, 3, padding=1),
            activation(),
        ]
        for _ in range(1, depth):
            layers.extend(
                [
                    nn.Conv2d(
                        5 * mem_channel_size - 1, 5 * mem_channel_size - 1, 3, padding=1
                    ),
                    activation(),
                ]
            )
        layers.append(nn.Conv2d(5 * mem_channel_size - 1, 1, 3, padding=1))

        self.layers = nn.Sequential(*layers)

    def forward(self, z):
        return self.layers(z).reshape(-1, *self.data_size)


class Unet2015(nn.Module):
    """Two-dimensional UNet based on original architecture.

    Args:
        n_input_scalar_components (int): Number of scalar components in the model
        n_input_vector_components (int): Number of vector components in the model
        n_output_scalar_components (int): Number of output scalar components in the model
        n_output_vector_components (int): Number of output vector components in the model
        time_history (int): Number of time steps in the input.
        time_future (int): Number of time steps in the output.
        hidden_channels (int): Number of hidden channels.
        activation (str): Activation function.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        # n_input_scalar_components: int,
        # n_input_vector_components: int,
        # n_output_scalar_components: int,
        # n_output_vector_components: int,
        # time_history: int,
        # time_future: int,
        hidden_channels: int,
        activation: str,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        # self.n_input_scalar_components = n_input_scalar_components
        # self.n_input_vector_components = n_input_vector_components
        # self.n_output_scalar_components = n_output_scalar_components
        # self.n_output_vector_components = n_output_vector_components
        # self.time_history = time_history
        # self.time_future = time_future
        self.hidden_channels = hidden_channels
        self.activation = activation()
        if self.activation is None:
            raise NotImplementedError(f"Activation {activation} not implemented")

        # in_channels = time_history * (self.n_input_scalar_components + self.n_input_vector_components * 2)
        # out_channels = time_future * (self.n_output_scalar_components + self.n_output_vector_components * 2)

        features = hidden_channels
        self.encoder1 = Unet2015._block(
            self.in_channels, features, name="enc1", activation=self.activation
        )
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.encoder2 = Unet2015._block(
            features, features * 2, name="enc2", activation=self.activation
        )
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.encoder3 = Unet2015._block(
            features * 2, features * 4, name="enc3", activation=self.activation
        )
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.encoder4 = Unet2015._block(
            features * 4, features * 8, name="enc4", activation=self.activation
        )
        self.pool4 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.bottleneck = Unet2015._block(
            features * 8, features * 16, name="bottleneck", activation=self.activation
        )

        self.upconv4 = nn.ConvTranspose2d(
            features * 16, features * 8, kernel_size=2, stride=2
        )
        self.decoder4 = Unet2015._block(
            (features * 8) * 2, features * 8, name="dec4", activation=self.activation
        )
        self.upconv3 = nn.ConvTranspose2d(
            features * 8, features * 4, kernel_size=2, stride=2
        )
        self.decoder3 = Unet2015._block(
            (features * 4) * 2, features * 4, name="dec3", activation=self.activation
        )
        self.upconv2 = nn.ConvTranspose2d(
            features * 4, features * 2, kernel_size=2, stride=2
        )
        self.decoder2 = Unet2015._block(
            (features * 2) * 2, features * 2, name="dec2", activation=self.activation
        )
        self.upconv1 = nn.ConvTranspose2d(
            features * 2, features, kernel_size=2, stride=2
        )
        self.decoder1 = Unet2015._block(
            features * 2, features, name="dec1", activation=self.activation
        )

        self.conv = nn.Conv2d(
            in_channels=features, out_channels=self.out_channels, kernel_size=1
        )

    def forward(self, x):
        x = x.unsqueeze(1)
        assert x.dim() == 5
        orig_shape = x.shape
        x = x.reshape(x.size(0), -1, *x.shape[3:])
        enc1 = self.encoder1(x)
        enc2 = self.encoder2(self.pool1(enc1))
        enc3 = self.encoder3(self.pool2(enc2))
        enc4 = self.encoder4(self.pool3(enc3))

        bottleneck = self.bottleneck(self.pool4(enc4))

        dec4 = self.upconv4(bottleneck)
        dec4 = torch.cat((dec4, enc4), dim=1)
        dec4 = self.decoder4(dec4)
        dec3 = self.upconv3(dec4)
        dec3 = torch.cat((dec3, enc3), dim=1)
        dec3 = self.decoder3(dec3)
        dec2 = self.upconv2(dec3)
        dec2 = torch.cat((dec2, enc2), dim=1)
        dec2 = self.decoder2(dec2)
        dec1 = self.upconv1(dec2)
        dec1 = torch.cat((dec1, enc1), dim=1)
        dec1 = self.decoder1(dec1)
        out = self.conv(dec1)
        return out.squeeze(1)
        # return out.reshape(orig_shape[0], -1, *orig_shape[2:])

    @staticmethod
    def _block(in_channels, features, name, activation=nn.Tanh()):
        return nn.Sequential(
            OrderedDict(
                [
                    (
                        name + "conv1",
                        nn.Conv2d(
                            in_channels=in_channels,
                            out_channels=features,
                            kernel_size=3,
                            padding=1,
                            bias=False,
                        ),
                    ),
                    (name + "norm1", nn.BatchNorm2d(num_features=features)),
                    (name + "act1", activation),
                    (
                        name + "conv2",
                        nn.Conv2d(
                            in_channels=features,
                            out_channels=features,
                            kernel_size=3,
                            padding=1,
                            bias=False,
                        ),
                    ),
                    (name + "norm2", nn.BatchNorm2d(num_features=features)),
                    (name + "act2", activation),
                ]
            )
        )


class DDE_DMDROM_NS(nn.Module):
    def __init__(
        self,
        delays,
        A,
        hidden_channels,
        activation=nn.ReLU,
    ):
        super().__init__()
        self.delays = torch.nn.Parameter(delays)
        self.residual = Unet2015(len(delays) + 1, 1, hidden_channels, activation)
        self.register_buffer("A", A)
        self.flat = nn.Flatten()

    def forward(self, t, z, args, *, history):
        return self.batch_eval(z) + self.residual(torch.stack([z, *history], dim=1)).squeeze(1)

    def batch_eval(self, z):
        """X_batch to one time step corresponds to [N, #features]"""
        return torch.einsum("ij,jb->bi", self.A, self.flat(z).T).reshape(z.shape)


class ODE_DMDROM_NS(nn.Module):
    def __init__(
        self,
        A,
        hidden_channels,
        activation=nn.ReLU,
    ):
        super().__init__()
        self.residual = Unet2015(1, 1, hidden_channels, activation)
        self.register_buffer("A", A)
        self.flat = nn.Flatten()

    def forward(self, t, z, args):
        return self.batch_eval(z) + self.residual(z.unsqueeze(1)).squeeze(1)

    def batch_eval(self, z):
        """X_batch to one time step corresponds to [N, #features]"""
        return torch.einsum("ij,jb->bi", self.A, self.flat(z).T).reshape(z.shape)

class DDEROMNODE(nn.Module):
    def __init__(
        self,
        modes,
        rom,
        in_size,
        out_size,
        width_size,
        depth,
        activation=nn.ReLU,
    ):
        super().__init__()
        self.residual = MLP(
            in_size,
            hidden_channels=depth * [width_size] + [out_size],
            activation_layer=activation,
        )
        self.rom = rom
        self.linear = nn.parameter.Parameter(
            to_tensor(rom.linear_proj_op), requires_grad=False
        )
        self.nl = nn.parameter.Parameter(to_tensor(rom.nl_proj_op), requires_grad=False)
        self.modes = modes

    def forward(self, t, z, args):
        return (
            self.residual(z)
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
