import os
import sys

# dirty way of doing it should do __init__ instead
sys.path.insert(1, os.getcwd() + "/../")

import warnings
import pandas as pd
import numpy as np
import torch
from parametric_ks import to_tensor
from torch.utils.data import DataLoader
from cd_rom_public.cd_rom import training_assets
from cd_rom_public.cd_rom import KS, cdrom, rom, training_assets
from dde_closure_modelling.models.garlerkin_rom import QuadraticGalerkinROM
from dde_closure_modelling.models.models import DDEROM, ODEROM
from parametric_ks import ParametricKS as PKS
from pod_basis import PODBasis
from torchdde import RK4
from trainer.dde_trainer import DDETrainer
from trainer.ode_trainer import ODETrainer


warnings.filterwarnings("ignore")

#### PLOTTING FOR POD GARLERKIN ####

device = "cpu"

dir_to_add = "../"
data_path = dir_to_add + "titanic/meta_data/"
nb_modes = 10  # 4, 8, 10
print(f"nb_modes {nb_modes}")

dic_path = {
    4: "4_modes_50_patience",
    8: "8_modes_50_patience_lr_01",
    10: "10_modes_50_patience_lr_0005",
}
directory = [dic_path[nb_modes]]

train_data = np.load(dir_to_add + "../data/ks_rom/train_data.npy")
test_data = np.load(dir_to_add + "../data/ks_rom/test_data.npy")
ts_train = np.load(dir_to_add + "../data/ks_rom/train_ts.npy")
ts_test = np.load(dir_to_add + "../data/ks_rom/ts_test.npy")

ts_train = to_tensor(ts_train).to(device)
ts_test = to_tensor(ts_test).to(device)

dt = ts_train[1] - ts_train[0]
loss_fn = torch.nn.MSELoss()
n_warmup = 30

snapshots = train_data.reshape(-1, train_data.shape[-1]).T
V = rom.PODBasis(snapshots, nb_modes)
KS_system = KS.ParametricKS()

a_train_data = to_tensor(V.reduce(snapshots)).T
a_test_data = to_tensor(V.reduce(test_data.reshape(-1, test_data.shape[-1]).T)).T

a_train_data = a_train_data.reshape(train_data.shape[0], train_data.shape[1], -1)
a_test_data = a_test_data.reshape(test_data.shape[0], test_data.shape[1], -1)

a_train_data = a_train_data.to(device)
a_test_data = a_test_data.to(device)


print(f"cd rom data shape {a_test_data.shape[1] - n_warmup}, warmup {n_warmup}")
cd_rom_testloss = []
for sub_path in [directory[0]]:
    sub_fold = os.listdir(data_path + "/" + sub_path + "/cdrom")
    for sub in sub_fold:
        data = torch.load(
            data_path + sub_path + "/cdrom/" + sub + "/best_model.trch",
            map_location=torch.device("cpu"),
        )

        KS_rom = rom.QuadraticGalerkinROM(V, KS_system)
        cd_rom = cdrom.CDROM(
            KS_rom,
            40,
            128,
            dt.cpu().numpy(),
            10 * dt.cpu().numpy(),
            default_substeps=1,
        )
        del KS_rom
        cd_rom = cd_rom.to(device)
        cd_rom.load_state_dict(data["model_state"])
        loader = DataLoader(
            training_assets.TensorDatasetWrapper(
                a_test_data, ts_test.shape[0] - n_warmup, n_warmup
            ),
            batch_size=64,
            shuffle=False,
        )

        cd_rom.eval()
        loss1 = []
        for i, (warmup_data, traj_data) in enumerate(loader):
            warmup_data, traj_data = warmup_data.to(device), traj_data.to(device)
            cd_rom_pred = cd_rom.integrate(
                warmup_data,
                dt,
                ts_test.shape[0] - n_warmup - 1,
            )
            cd_rom_pred = cd_rom_pred[..., : cd_rom.z_size]
            loss1.append(loss_fn(cd_rom_pred[:, :300], traj_data[:, :300]).item())
        cd_rom_testloss.append(np.mean(loss1))


print("####################")
print(cd_rom_testloss)
print(f"Mean and std of test losses {nb_modes} modes")
print(f"CD_ROM MSE : {np.mean(cd_rom_testloss)} +/- {np.std(cd_rom_testloss)}")


dde_rom_testloss = []
for sub_path in directory:
    sub_fold = os.listdir(data_path + sub_path + "/dde_rom")
    for sub in sub_fold:
        pod_basis = PODBasis(
            path=data_path + "/" + sub_path + "/dde_rom/" + sub + "/dde/saved_data/"
        )
        param_ks = PKS()
        ks_rom = QuadraticGalerkinROM(pod_basis, param_ks)
        list_delays = torch.ones((1,))

        width, depth, activation = 128, 4, torch.nn.SiLU  # 64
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
        dderom.load_state_dict(
            torch.load(
                data_path
                + "/"
                + sub_path
                + "/dde_rom/"
                + sub
                + "/dde/saved_data/best_model.pt",
                map_location=torch.device("cpu"),
            )
        )
        dderom = dderom.to(device)

        trainer = DDETrainer(
            pod_basis,
            dderom,
            lr_init=1,
            lr_final=1 / 100,
            saving_path=".",
            solver=RK4(),
            create_dir=False,
        )

        dderom.eval()

        ts_aux, dderom_pred, dderom_gt = trainer.evaluate(
            ts_test, a_test_data, ts_test.shape[0], False
        )
        idx = (ts_train >= max(dderom.delays)).nonzero().flatten()[0]
        dde_rom_testloss.append(
            loss_fn(dderom_pred[:, :300], dderom_gt[:, :300]).item()
        )

        del pod_basis, ks_rom, dderom, trainer

print("####################")
print(dde_rom_testloss)
print(f"DDE_ROM MSE : {np.mean(dde_rom_testloss)} +/- {np.std(dde_rom_testloss)}")


directory = [directory[0] + "_ode"]
ode_rom_testloss = []
for sub_path in directory:
    sub_fold = os.listdir(data_path + sub_path + "/dde_rom")
    for sub in sub_fold:
        pod_basis = PODBasis(
            path=data_path + "/" + sub_path + "/dde_rom/" + sub + "/ode/saved_data/"
        )
        param_ks = PKS()
        ks_rom = QuadraticGalerkinROM(pod_basis, param_ks)

        width, depth, activation = 128, 4, torch.nn.SiLU
        oderom = ODEROM(
            modes=pod_basis.modes,
            rom=ks_rom,
            in_size=nb_modes,
            out_size=nb_modes,
            width_size=width,
            depth=depth,
            activation=activation,
        )
        oderom.load_state_dict(
            torch.load(
                data_path
                + sub_path
                + "/dde_rom/"
                + sub
                + "/ode/saved_data/best_model.pt",
                map_location=torch.device("cpu"),
            )
        )
        oderom = oderom.to(device)

        trainer = ODETrainer(
            pod_basis,
            oderom,
            lr_init=1,
            lr_final=1 / 100,
            saving_path=".",
            solver=RK4(),
            create_dir=False,
        )

        oderom.eval()

        ts_aux, oderom_pred, oderom_gt = trainer.evaluate(
            ts_test, a_test_data, ts_test.shape[0], False
        )
        # print(f"dde rom data shape {a_test_data[:, idx:].shape[1]}")
        ode_rom_testloss.append(
            loss_fn(oderom_pred[:, :300], oderom_gt[:, :300]).item()
        )
        del pod_basis, ks_rom, oderom, trainer

print("####################")
print(ode_rom_testloss)
print(f" ODE ROM MSE : {np.mean(ode_rom_testloss)} +/- {np.std(ode_rom_testloss)}")

data = {
    "MODEL": ["CDROM", "ODEROM", "DDEROM"],
    "mean_loss": [
        np.mean(cd_rom_testloss),
        np.mean(ode_rom_testloss),
        np.mean(dde_rom_testloss),
    ],
    "std_loss": [
        np.std(cd_rom_testloss),
        np.std(ode_rom_testloss),
        np.std(dde_rom_testloss),
    ],
}
# Create DataFrame
df = pd.DataFrame(data)
print(df)
