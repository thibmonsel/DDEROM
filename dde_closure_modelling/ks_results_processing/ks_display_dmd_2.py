import os
import sys

# dirty way of doing it should do __init__ instead
sys.path.insert(1, os.getcwd() + "/../")

import random
import matplotlib.pyplot as plt
import numpy as np
import torch

from pydmd import DMD
from dde_closure_modelling.models import to_tensor
import torch.nn as nn
from torchdde import RK4
from trainer.dmd_dde_trainer import DMDDDETrainer
from trainer.dmd_ode_trainer import DMDODETrainer
from dde_closure_modelling.models.models import DDE_DMDROM, ODE_DMDROM

font = {"size": 35}
plt.rc("font", **font)
np.random.seed(np.random.randint(0, 1000))
#### LOADING DATA #####

device = "cpu"
dir_to_add = "../"
test_data = np.load(dir_to_add + "../data/ks_rom/test_data.npy")[:, :300]
ts_test = np.load(dir_to_add + "../data/ks_rom/ts_test.npy")[:300]

test_data = to_tensor(test_data).to(device)
ts_test = to_tensor(ts_test).to(device)
dt = ts_test[1] - ts_test[0]
dt = dt.to(device)

train_data = np.load(dir_to_add + "../data/ks_rom/train_data.npy")
X = train_data[:, :-1].reshape(-1, 128).T
Y = train_data[:, 1:].reshape(-1, 128).T
dmd = DMD(svd_rank=40).fit(X, Y)
print("finished generating data...")
print("finished generating data...")

data_path = dir_to_add + "titanic/meta_data/"
directory = ["dmd_rom_lr_001_patience_30_init_20"]

random.shuffle(directory)
sub_sub_fol = os.listdir(data_path + directory[0] + "/dmd_rom")
random.shuffle(sub_sub_fol)

idx = np.random.randint(0, len(directory))
list_delays = torch.ones((1,))
width, depth, activation = 86, 4, nn.SiLU

dderom_path = [
    os.path.join(data_path + directory[idx] + "/dmd_rom/", o)
    for o in os.listdir(data_path + directory[idx] + "/dmd_rom/")
    if os.path.isdir(os.path.join(data_path + directory[idx] + "/dmd_rom/", o))
]
random.shuffle(dderom_path)

dderom = DDE_DMDROM(
    delays=list_delays,
    dmd=dmd,
    in_size=test_data.shape[-1],
    out_size=test_data.shape[-1],
    width_size=width,
    depth=depth,
    dt=dt,
    activation=activation,
)
dderom = dderom.to(device)


dderom.load_state_dict(
    torch.load(
        dderom_path[0] + "/dde/saved_data/last_model.pt",
        map_location=torch.device("cpu"),
    )
)

### loading ODE DMD ROM ###
directory = ["dmd_rom_lr_001_patience_30_init_20_ode"]
ode_dmd_rom_path = [
    os.path.join(data_path + directory[idx] + "/dmd_rom/", o)
    for o in os.listdir(data_path + directory[idx] + "/dmd_rom/")
    if os.path.isdir(os.path.join(data_path + directory[idx] + "/dmd_rom/", o))
]
random.shuffle(ode_dmd_rom_path)


ode_dmd_rom = ODE_DMDROM(
    dmd=dmd,
    in_size=test_data.shape[-1],
    out_size=test_data.shape[-1],
    width_size=width,
    depth=depth,
    dt=dt,
    activation=activation,
)
ode_dmd_rom = ode_dmd_rom.to(device)

ode_dmd_rom.load_state_dict(
    torch.load(
        ode_dmd_rom_path[0] + "/ode/saved_data/last_model.pt",
        map_location=torch.device("cpu"),
    )
)

for i in range(8):
    rdn_idx = np.random.randint(0, test_data.shape[0])
    l = []
    X0 = test_data[rdn_idx, 0].cpu().detach().numpy()
    for t in ts_test:
        new_X0 = dmd.predict(X0)
        l.append(new_X0)
        X0 = new_X0
    l = np.stack(l, axis=1)
    dmd_pred = l.real.T

    trainer = DMDDDETrainer(
        dderom,
        lr_init=1,
        lr_final=1 / 100,
        saving_path=".",
        solver=RK4(),
        create_dir=False,
    )

    dderom.eval()

    ts_aux, dderom_pred, dderom_gt = trainer.evaluate(
        ts_test, test_data, ts_test.shape[0], False
    )

    ode_trainer = DMDODETrainer(
        ode_dmd_rom,
        lr_init=1,
        lr_final=1 / 100,
        saving_path=".",
        solver=RK4(),
        create_dir=False,
    )

    ode_dmd_rom.eval()

    ts_aux, oderom_pred, oderom_gt = ode_trainer.evaluate(
        ts_test, test_data, ts_test.shape[0], False
    )

    diff = torch.abs(dderom_pred[rdn_idx] - dderom_gt[rdn_idx]).detach().numpy()
    diff2 = torch.abs(oderom_pred[rdn_idx] - oderom_gt[rdn_idx]).detach().numpy()

    maxi, mini = min(np.min(diff), np.min(diff2)), max(np.max(diff), np.max(diff2))
    colormap = plt.set_cmap("Spectral")
    plt.figure(figsize=(45, 35))
    plt.suptitle("DMD predictions")
    plt.subplot(2, 5, 1)
    plt.title("Ground Truth")
    plt.imshow(dderom_gt[rdn_idx], extent=[0, 22, ts_aux[-1], ts_aux[0]])
    plt.colorbar(location="bottom")
    plt.subplot(2, 5, 2)
    plt.title("DDE-ROM")
    plt.imshow(
        dderom_pred[rdn_idx].detach().numpy(), extent=[0, 22, ts_aux[-1], ts_aux[0]]
    )
    plt.colorbar(location="bottom")
    plt.subplot(2, 5, 3)
    plt.title("ROM")
    plt.imshow(dmd_pred, extent=[0, 22, ts_aux[-1], ts_aux[0]])
    plt.colorbar(location="bottom")
    plt.subplot(2, 5, 4)
    plt.title("Diff ROM & Truth")
    plt.imshow(
        np.abs(dderom_gt[rdn_idx] - dmd_pred[: dderom_gt.shape[1]]),
        extent=[0, 22, ts_aux[-1], ts_aux[0]],
    )
    plt.colorbar(location="bottom")
    plt.subplot(2, 5, 5)
    plt.title("Diff DDE-ROM & Truth")
    plt.imshow(diff, vmin=mini, vmax=maxi, extent=[0, 22, ts_aux[-1], ts_aux[0]])
    plt.colorbar(
        location="bottom",
    )

    plt.subplot(2, 5, 6)
    plt.title("Ground Truth")
    plt.imshow(oderom_gt[rdn_idx], extent=[0, 22, ts_test[-1], ts_test[0]])
    plt.colorbar(location="bottom")
    plt.subplot(2, 5, 7)
    plt.title("ODE-ROM")
    plt.imshow(
        oderom_pred[rdn_idx].detach().numpy(), extent=[0, 22, ts_test[-1], ts_test[0]]
    )
    plt.colorbar(location="bottom")
    plt.subplot(2, 5, 8)
    plt.title("ROM")
    plt.imshow(dmd_pred, extent=[0, 22, ts_test[-1], ts_test[0]])
    plt.colorbar(location="bottom")
    plt.subplot(2, 5, 9)
    plt.title("Diff ROM & Truth")
    plt.imshow(
        np.abs(oderom_gt[rdn_idx] - dmd_pred[: oderom_gt.shape[1]]),
        extent=[0, 22, ts_test[-1], ts_test[0]],
    )
    plt.colorbar(location="bottom")
    plt.subplot(2, 5, 10)
    plt.title("Diff ODE-ROM & Truth")
    plt.imshow(diff2, vmin=mini, vmax=maxi, extent=[0, 22, ts_test[-1], ts_test[0]])
    plt.colorbar(location="bottom")
    plt.savefig(dir_to_add + f"images/ks_dmd_predictions_{i}.png")
    plt.close()
