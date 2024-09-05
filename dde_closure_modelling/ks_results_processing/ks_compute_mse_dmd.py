import os
import sys

# dirty way of doing it should do __init__ instead
sys.path.insert(1, os.getcwd() + "/../")
from torch.utils.data import DataLoader
import numpy as np
import torch
from dde_closure_modelling.models.models import to_tensor
from pydmd import DMD
from cd_rom_public.cd_rom.cdrom import DMDCDROM
from cd_rom_public.cd_rom import training_assets

from torchdde import RK4
from trainer.dmd_dde_trainer import DMDDDETrainer
from trainer.dmd_ode_trainer import DMDODETrainer
from dde_closure_modelling.models.models import DDE_DMDROM, ODE_DMDROM
import pandas as pd
import warnings

warnings.filterwarnings("ignore")
torch.set_default_dtype(torch.float32)

device = "cpu"
dir_to_add = "../"
data_path = dir_to_add + "titanic/meta_data/"

print("getting dmd test losses")

directory = ["dmd_rom_lr_001_patience_30_init_20"]
loss_fn = torch.nn.MSELoss()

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

n_warmup = 30
cd_rom_testloss = []
for sub_path in directory:
    sub_fold = os.listdir(data_path + sub_path + "/cd_dmd_rom/")
    for sub in sub_fold:
        data = torch.load(
            data_path + sub_path + "/cd_dmd_rom/" + sub + "/best_model.trch",
            map_location=torch.device("cpu"),
        )

        cd_dmd_rom = DMDCDROM(
            dt,
            train_data.shape[-1],
            dmd,
            128,
            64,
            dt.cpu().numpy(),
            10 * dt.cpu().numpy(),
            default_substeps=1,
        )

        cd_dmd_rom.load_state_dict(data["model_state"])
        cd_dmd_rom = cd_dmd_rom.to(device)
        loader = DataLoader(
            training_assets.TensorDatasetWrapper(
                test_data, ts_test.shape[0] - n_warmup, n_warmup
            ),
            batch_size=64,
            shuffle=False,
        )

        cd_dmd_rom.eval()
        loss1 = []
        for i, (warmup_data, traj_data) in enumerate(loader):
            warmup_data, traj_data = warmup_data.to(device), traj_data.to(device)
            cd_rom_pred = cd_dmd_rom.integrate(
                warmup_data, dt, ts_test.shape[0] - n_warmup - 1
            )
            cd_rom_pred = cd_rom_pred[..., : cd_dmd_rom.z_size]
            scalar = loss_fn(cd_rom_pred, traj_data).item()
            loss1.append(scalar)
        cd_rom_testloss.append(np.mean(loss1))
        del cd_dmd_rom

print(f"CD_ROM DMD MSE : {np.mean(cd_rom_testloss)} +/- {np.std(cd_rom_testloss)}")

dde_rom_testloss = []
for sub_path in directory:
    sub_fold = os.listdir(data_path + sub_path + "/dmd_rom")
    for sub in sub_fold:
        list_delays = torch.ones((1,))
        width, depth, activation = 86, 4, torch.nn.SiLU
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

        dderom.load_state_dict(
            torch.load(
                data_path
                + sub_path
                + "/dmd_rom/"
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
        del dderom

print(f"DDE_ROM DMD MSE : {np.mean(dde_rom_testloss)} +/- {np.std(dde_rom_testloss)}")

ode_rom_testloss = []
for sub_path in [directory[0] + "_ode"]:
    sub_fold = os.listdir(data_path + sub_path + "/dmd_rom")
    for sub in sub_fold:
        width, depth, activation = 86, 4, torch.nn.SiLU
        oderom = ODE_DMDROM(
            dmd=dmd,
            in_size=test_data.shape[-1],
            out_size=test_data.shape[-1],
            width_size=width,
            depth=depth,
            dt=dt,
            activation=activation,
        )

        oderom.load_state_dict(
            torch.load(
                data_path
                + sub_path
                + "/dmd_rom/"
                + sub
                + "/ode/saved_data/last_model.pt",
                map_location=torch.device("cpu"),
            )
        )
        oderom = oderom.to(device)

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
        del oderom


print(f"ODE_ROM DMD MSE : {np.mean(ode_rom_testloss)} +/- {np.std(ode_rom_testloss)}")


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
    "loss_values": [cd_rom_testloss, ode_rom_testloss, dde_rom_testloss],
}
# Create DataFrame
df = pd.DataFrame(data)
print(df)
