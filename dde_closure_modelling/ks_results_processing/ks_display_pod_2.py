import os
import sys

# dirty way of doing it should do __init__ instead
sys.path.insert(1, os.getcwd() + "/../")

import random
import seaborn as sns

import matplotlib.pyplot as plt
import numpy as np
import torch

from cd_rom_public.cd_rom import KS, rom
from dde_closure_modelling.models.garlerkin_rom import QuadraticGalerkinROM
from dde_closure_modelling.models.models import DDEROM, ODEROM
from dde_closure_modelling.models.parametric_ks import ParametricKS as PKS
from dde_closure_modelling.models import to_tensor
from dde_closure_modelling.models.pod_basis import PODBasis

from torchdde import RK4
from trainer.dde_trainer import DDETrainer
from trainer.ode_trainer import ODETrainer


def compare_statistics(data_gt, data_pred, label, datapred2=None):
    nb_modes = a_test_data.shape[-1]
    if nb_modes > 10:
        row, col = nb_modes // 5, 5
    else:
        row, col = nb_modes // 2, 2
    for i in range(nb_modes):
        plt.subplot(row, col, i + 1)

        sns.kdeplot(
            data=data_gt[..., i].flatten(),
            ax=plt.gca(),
            linewidth=8.0,
            label=label[0],
        )
        sns.kdeplot(
            data=data_pred[..., i].flatten(),
            ax=plt.gca(),
            linestyle="--",
            label=label[1],
            linewidth=8.0,
            color="#2ca02c",
        )
        if datapred2 is not None:
            sns.kdeplot(
                data=datapred2[..., i].flatten(),
                linestyle="--",
                ax=plt.gca(),
                label=label[2],
                linewidth=8.0,
                color="#ff7f0e",
            )
        plt.title(r"$\alpha_{:}$".format(i))
    # plt.tight_layout()
    plt.legend()


font = {"size": 35}
plt.rc("font", **font)
np.random.seed(np.random.randint(0, 1000))
device = "cpu"
#### LOADING DATA #####
dir_to_add = "../"
data_saving_path = dir_to_add + "../data/"
dataset = "ks_rom"
test_data = np.load(data_saving_path + dataset + "/test_data.npy")[:, :300]
ts_test = np.load(data_saving_path + dataset + "/ts_test.npy")[:300]
ts_test = to_tensor(ts_test).to(device)
dt = ts_test[1] - ts_test[0]

print("finished generating data...")

nb_modes = 8
data_path = dir_to_add + "titanic/meta_data/"

dic_path = {
    4: "4_modes_50_patience",
    8: "8_modes_50_patience_lr_01",
    10: "10_modes_50_patience_lr_0005",
}
directory = [dic_path[nb_modes]]

sub_fold = [directory[0]]
sub_sub_fol = os.listdir(data_path + sub_fold[0] + "/dde_rom")
random.shuffle(sub_sub_fol)

pod_path = data_path + sub_fold[0] + "/dde_rom/" + sub_sub_fol[0] + "/dde/saved_data/"
V = rom.PODBasis(path=pod_path)
KS_system = KS.ParametricKS()

a_test_data = to_tensor(V.reduce(test_data.reshape(-1, test_data.shape[-1]).T)).T
a_test_data = a_test_data.reshape(test_data.shape[0], ts_test.shape[0], -1)
a_test_data = a_test_data.to(device)

idx = np.random.randint(0, len(sub_fold))

### loading DDE
pod_basis = PODBasis(path=pod_path)
param_ks = PKS()
ks_rom = QuadraticGalerkinROM(pod_basis, param_ks)

idx = np.random.randint(0, len(directory))
list_delays = torch.tensor([1.0])

list_delays = torch.ones((1,))
width, depth, activation = 128, 4, torch.nn.SiLU
dderom = DDEROM(
    delays=list_delays,
    modes=pod_basis.modes,
    rom=ks_rom,
    in_size=nb_modes,
    out_size=nb_modes,
    width_size=width,
    depth=depth,
    activation=activation,
)


dderom_path = [
    os.path.join(data_path + directory[idx] + "/dde_rom/", o)
    for o in os.listdir(data_path + directory[idx] + "/dde_rom/")
    if os.path.isdir(os.path.join(data_path + directory[idx] + "/dde_rom/", o))
]
random.shuffle(dderom_path)

dderom.load_state_dict(
    torch.load(
        dderom_path[0] + "/dde/saved_data/best_model.pt",
        map_location=torch.device("cpu"),
    )
)
dderom = dderom.to(device)

### loading ODE-ROM

oderom = ODEROM(
    modes=pod_basis.modes,
    rom=ks_rom,
    in_size=nb_modes,
    out_size=nb_modes,
    width_size=width,
    depth=depth,
    activation=activation,
)
directory = [directory[0] + "_ode"]
oderom_path = [
    os.path.join(data_path + directory[idx] + "/dde_rom/", o)
    for o in os.listdir(data_path + directory[idx] + "/dde_rom/")
    if os.path.isdir(os.path.join(data_path + directory[idx] + "/dde_rom/", o))
]
random.shuffle(oderom_path)

oderom.load_state_dict(
    torch.load(
        oderom_path[0] + "/ode/saved_data/best_model.pt",
        map_location=torch.device("cpu"),
    )
)
oderom = oderom.to(device)

dde_trainer = DDETrainer(
    pod_basis,
    dderom,
    lr_init=1,
    lr_final=1 / 100,
    saving_path=".",
    solver=RK4(),
    create_dir=False,
)

ode_trainer = ODETrainer(
    pod_basis,
    oderom,
    lr_init=1,
    lr_final=1 / 100,
    saving_path=".",
    solver=RK4(),
    create_dir=False,
)
for i in range(10):
    rdn_idx = np.random.randint(0, a_test_data.shape[0])

    oderom.eval()

    ts_aux, oderom_pred, oderom_gt = ode_trainer.evaluate(
        ts_test, a_test_data, ts_test.shape[0], False
    )

    reconstruct_oderom_pred = pod_basis.reconstruct(oderom_pred.cpu().detach().numpy())
    reconstruct_oderom_gt = pod_basis.reconstruct(oderom_gt.cpu().detach().numpy())
    print(
        "reconstruct_oderom_pred reconstruct_oderom_gt",
        reconstruct_oderom_pred.shape,
        reconstruct_oderom_gt.shape,
    )

    oderom_rom_pred = (
        dde_trainer.solver.integrate(
            ode_trainer.model.call_rom, ts_test, a_test_data[:, 0], None
        )
        .cpu()
        .detach()
        .numpy()
    )
    reconstruct_oderom_rom_pred = pod_basis.reconstruct(oderom_rom_pred)

    dderom.eval()

    ts_aux, dderom_pred, dderom_gt = dde_trainer.evaluate(
        ts_test, a_test_data, ts_test.shape[0], False
    )
    reconstruct_dderom_pred = pod_basis.reconstruct(dderom_pred.cpu().detach().numpy())
    reconstruct_dderom_gt = pod_basis.reconstruct(dderom_gt.cpu().detach().numpy())
    print(
        "reconstruct_dderom_pred reconstruct_dderom_gt",
        reconstruct_dderom_pred.shape,
        reconstruct_dderom_gt.shape,
    )

    print("dderom_pred, dderom_gt", dderom_pred.shape, dderom_gt.shape)
    dderom_rom_pred = (
        dde_trainer.solver.integrate(
            dde_trainer.model.call_rom, ts_test, a_test_data[:, 0], None
        )
        .cpu()
        .detach()
        .numpy()
    )
    reconstruct_dderom_rom_pred = pod_basis.reconstruct(dderom_rom_pred)
    print(
        "dderom_rom_pred reconstruct_dderom_rom_pred",
        dderom_rom_pred.shape,
        reconstruct_dderom_rom_pred.shape,
    )

    reconstruct_a_test_data = pod_basis.reconstruct(a_test_data.cpu().detach().numpy())
    print("reconstruct_a_test_data", reconstruct_a_test_data.shape)

    diff = np.abs(reconstruct_dderom_gt[rdn_idx] - reconstruct_dderom_pred[rdn_idx])
    diff2 = np.abs(reconstruct_oderom_gt[rdn_idx] - reconstruct_oderom_pred[rdn_idx])

    mini, maxi = min(0, np.min(diff), np.min(diff2)), max(np.max(diff), np.max(diff2))
    colormap = plt.set_cmap("Spectral")
    plt.figure(figsize=(45, 35))
    plt.subplot(2, 5, 1)
    plt.title("Ground Truth ")
    plt.imshow(reconstruct_dderom_gt[rdn_idx], extent=[0, 22, ts_test[-1], ts_test[0]])
    plt.colorbar(location="bottom")
    plt.subplot(2, 5, 2)
    plt.title("DDE-ROM")
    plt.imshow(
        reconstruct_dderom_pred[rdn_idx], extent=[0, 22, ts_test[-1], ts_test[0]]
    )
    plt.colorbar(location="bottom")
    plt.subplot(2, 5, 3)
    plt.title("ROM")
    plt.imshow(
        reconstruct_dderom_rom_pred[rdn_idx], extent=[0, 22, ts_test[-1], ts_test[0]]
    )
    plt.colorbar(location="bottom")
    plt.subplot(2, 5, 4)
    plt.title(f"Diff ROM & Truth")
    plt.imshow(
        np.abs(reconstruct_a_test_data[rdn_idx] - reconstruct_dderom_rom_pred[rdn_idx]),
        vmin=mini,
        vmax=maxi,
        extent=[0, 22, ts_test[-1], ts_test[0]],
    )
    plt.colorbar(location="bottom")
    plt.subplot(2, 5, 5)
    plt.title(f"Diff DDE-ROM & Truth ")  # : mse = {np.mean(diff**2):.2e}
    plt.imshow(diff, vmin=mini, vmax=maxi, extent=[0, 22, ts_test[-1], ts_test[0]])
    plt.colorbar(
        location="bottom",
    )

    plt.subplot(2, 5, 6)
    plt.title("Ground Truth")
    plt.imshow(reconstruct_oderom_gt[rdn_idx], extent=[0, 22, ts_test[-1], ts_test[0]])
    plt.colorbar(location="bottom")
    plt.subplot(2, 5, 7)
    plt.title("ODE-ROM")
    plt.imshow(
        reconstruct_oderom_pred[rdn_idx], extent=[0, 22, ts_test[-1], ts_test[0]]
    )
    plt.colorbar(location="bottom")
    plt.subplot(2, 5, 8)
    plt.title("ROM")
    plt.imshow(
        reconstruct_oderom_rom_pred[rdn_idx], extent=[0, 22, ts_test[-1], ts_test[0]]
    )
    plt.colorbar(location="bottom")
    plt.subplot(2, 5, 9)
    plt.title("Diff ROM & Truth")
    plt.imshow(
        np.abs(reconstruct_oderom_rom_pred[rdn_idx] - reconstruct_oderom_gt[rdn_idx]),
        vmin=mini,
        vmax=maxi,
        extent=[0, 22, ts_test[-1], ts_test[0]],
    )
    plt.colorbar(location="bottom")
    plt.subplot(2, 5, 10)
    plt.title(f"Diff ODE-ROM & Truth ")  # : mse = {np.mean(diff2**2):.2e}
    plt.imshow(diff2, vmin=mini, vmax=maxi, extent=[0, 22, ts_test[-1], ts_test[0]])
    plt.colorbar(location="bottom")
    plt.tight_layout()
    plt.savefig(
        dir_to_add + f"images/ks_{nb_modes}_modes_full_state_predictions_{i}.png"
    )
    plt.close()

    plt.figure(figsize=(35, 25))
    nb_modes = a_test_data.shape[-1]
    if nb_modes > 10:
        row, col = nb_modes // 5, 5
    else:
        row, col = nb_modes // 2, 2
    for j in range(a_test_data.shape[-1]):
        plt.subplot(row, col, j + 1)
        plt.axvline(x=30, color="r")
        plt.plot(
            ts_test,
            a_test_data[rdn_idx, :, j].cpu().detach().numpy(),
            "--",
            label="Truth",
            linewidth=8.0,
        )
        plt.plot(
            ts_aux,
            dderom_pred[rdn_idx, :, j].cpu().detach().numpy(),
            label=f"DDEROM",
            linewidth=8.0,
        )
        plt.plot(
            ts_test,
            oderom_pred[rdn_idx, :, j].cpu().detach().numpy(),
            label=f"ODEROM ",
            linewidth=8.0,
        )
        # plt.plot(
        #     ts_test,
        #     dderom_rom_pred[rdn_idx, :, j],
        #     label=f"ROM ",
        #     linewidth=8.0,
        # )
        plt.title(r"$a_{:}$".format(j))
        plt.xlabel("t")
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        dir_to_add + "images/ks_{}_modes_predictions_{}.png".format(nb_modes, i)
    )
    plt.close()

    plt.figure(figsize=(35, 25))
    plt.title(sub_fold[0])
    compare_statistics(
        reconstruct_oderom_gt[:, :],
        reconstruct_oderom_pred[:, :],
        ["Truth", "ODE-ROM", "DDE-ROM"],
        reconstruct_dderom_pred[:, :],
    )
    plt.tight_layout()
    plt.savefig(dir_to_add + "images/ks_{}_modes_pdf_{}.png".format(nb_modes, i))
    plt.close()
