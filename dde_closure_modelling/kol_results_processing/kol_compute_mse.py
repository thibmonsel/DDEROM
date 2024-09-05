import os
import sys
import pickle

# dirty way of doing it should do __init__ instead
sys.path.insert(1, os.getcwd() + "/../")

import numpy as np
import torch
from parametric_ks import to_tensor
from pydmd import DMD

from parametric_ks import to_tensor
from torchdde import RK4
from trainer.dmd_dde_trainer import DMDDDETrainer
from trainer.dmd_ode_trainer import DMDODETrainer
from dde_closure_modelling.models.models import ODE_DMDROM_NS, DDE_DMDROM_NS
from cd_rom_public.cd_rom.cdrom import DMDCDROMNS
import warnings
import pandas as pd
import torch.nn as nn
from functorch.experimental import replace_all_batch_norm_modules_

warnings.filterwarnings("ignore")


device = "cpu"
loss_fn = torch.nn.MSELoss()

### TEST LOSSES FOR DMD ROMS ###

print("getting dmd test losses")

dir_to_add = "../"
data_path = dir_to_add + "titanic/meta_data/"
directory = ["kol_32_2_3_delays"]

dataset = "kolmogorov_32_2"
data = np.load(dir_to_add + "../data/" + dataset + "/data.npy")
ts_train = np.load(dir_to_add + "../data/" + dataset + "/ts.npy")

ts_test = ts_train
train_idx, val_idx, test_idx = (
    torch.load(dir_to_add + "../data/" + dataset + "/train_indices_1.pt"),
    torch.load(dir_to_add + "../data/" + dataset + "/val_indices_1.pt"),
    torch.load(dir_to_add + "../data/" + dataset + "/test_indices_1.pt"),
)

train_data, val_data, test_data = data[train_idx], data[val_idx], data[test_idx]
print(train_data.shape, val_data.shape, test_data.shape, ts_train.shape)

dt = ts_train[1] - ts_train[0]
X = train_data[:, :-1].reshape(-1, test_data.shape[-1] ** 2).T
Y = train_data[:, 1:].reshape(-1, test_data.shape[-1] ** 2).T
dmd = DMD(svd_rank=64).fit(X, Y)
A = torch.linalg.multi_dot(
    [
        to_tensor(dmd.modes),
        to_tensor(torch.diag(torch.log(to_tensor(dmd.eigs))) / dt),
        torch.linalg.pinv(to_tensor(dmd.modes)),
    ]
)
A = A.real.to(device)
mem_channel_size, hidden_channels = 6, 32
n_warmup = 10

test_data = to_tensor(test_data).to(device)
ts_test = to_tensor(ts_test).to(device)

dde_rom_testloss = []
for sub_path in directory:
    sub_fold = os.listdir(data_path + sub_path + "/ns_dderom_dmd")
    for sub in sub_fold:
        list_delays = torch.ones((3,))
        dderom = DDE_DMDROM_NS(
            delays=list_delays,
            A=A,
            hidden_channels=hidden_channels,
            activation=nn.SiLU,
        )
        replace_all_batch_norm_modules_(dderom)

        dderom.load_state_dict(
            torch.load(
                data_path
                + sub_path
                + "/ns_dderom_dmd/"
                + sub
                + "/dde/saved_data/best_model.pt",
                map_location=torch.device("cpu"),
            )
        )
        dderom = dderom.to(device)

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
        dde_rom_testloss.append(loss_fn(dderom_pred, dderom_gt).item())

print(f"DDE_ROM DMD MSE : {np.mean(dde_rom_testloss)} +/- {np.std(dde_rom_testloss)}")


ode_rom_testloss = []
for sub_path in ["kol_32_2_2_delays" + "_ode"]:
    sub_fold = os.listdir(data_path + sub_path + "/ns_dderom_dmd")
    for sub in sub_fold:
        dderom = ODE_DMDROM_NS(
            A=A,
            hidden_channels=hidden_channels,
            activation=nn.SiLU,
        )
        replace_all_batch_norm_modules_(dderom)

        dderom.load_state_dict(
            torch.load(
                data_path
                + sub_path
                + "/ns_dderom_dmd/"
                + sub
                + "/ode/saved_data/best_model.pt",
                map_location=torch.device("cpu"),
            )
        )
        oderom = dderom.to(device)

        trainer = DMDODETrainer(
            oderom,
            lr_init=1,
            lr_final=1 / 100,
            saving_path=".",
            solver=RK4(),
            create_dir=False,
        )

        oderom.eval()

        ts_aux, oderom_pred, oderom_gt = trainer.evaluate(
            ts_test, test_data, ts_test.shape[0], False
        )
        ode_rom_testloss.append(loss_fn(oderom_pred, oderom_gt).item())


print(dde_rom_testloss)
print(ode_rom_testloss)

print(f"DDE_ROM DMD MSE : {np.mean(dde_rom_testloss)} +/- {np.std(dde_rom_testloss)}")
print(f"ODE_ROM DMD MSE : {np.mean(ode_rom_testloss)} +/- {np.std(ode_rom_testloss)}")

data = {
    "MODEL": ["ODEROM", "DDEROM"],
    "mean_loss": [
        np.mean(ode_rom_testloss),
        np.mean(dde_rom_testloss),
    ],
    "std_loss": [
        np.std(ode_rom_testloss),
        np.std(dde_rom_testloss),
    ],
    "loss_values": [ode_rom_testloss, dde_rom_testloss],
}
# Create DataFrame
df = pd.DataFrame(data)
print(df)
