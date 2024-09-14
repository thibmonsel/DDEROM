import os
import warnings
import pandas as pd
import numpy as np
import torch
from dde_closure_modelling.models import to_tensor, ParametricKS as PKS, PODBasis
from torch.utils.data import DataLoader
from cd_rom_public.cd_rom import training_assets
from cd_rom_public.cd_rom import KS, cdrom, rom, training_assets
from dde_closure_modelling.models.garlerkin_rom import QuadraticGalerkinROM
from dde_closure_modelling.models.models import DDEROM, ODEROM

from torchdde import RK4
from dde_closure_modelling.trainer.dde_trainer import DDETrainer
from dde_closure_modelling.trainer.ode_trainer import ODETrainer
import argparse
import matplotlib

def has_subdirectory(path, sub_directory_name):
    subdirectory_path = os.path.join(path, sub_directory_name)
    return os.path.isdir(subdirectory_path)

if __name__ == "__main__":
    matplotlib.use("Agg")
    warnings.filterwarnings("ignore")

    parser = argparse.ArgumentParser(description="Running node experiments")
    parser.add_argument("--data_saving_path", required=True)
    parser.add_argument(
        "--saved_cdrom_path",
        nargs="+",
        type=str,
        help="A list of paths of the saved models to process",
    )
    parser.add_argument(
        "--saved_dderom_path",
        nargs="+",
        type=str,
        help="A list of paths of the saved models to process",
    )
    parser.add_argument(
        "--saved_oderom_path",
        nargs="+",
        type=str,
        help="A list of paths of the saved models to process",
    )
    parser.add_argument(
        "--dataset",
        required=True,
        choices=["ks_rom"],
    )
    parser.add_argument("--delays", type=int, required=True)
    parser.add_argument("--nb_modes", type=int, required=True)
    args = parser.parse_args()

    device = "cpu"
    nb_modes = args.nb_modes
    print(f"nb_modes {nb_modes}")

    train_data = np.load(args.data_saving_path + "/" + args.dataset + "/train_data.npy")
    test_data = np.load(args.data_saving_path + "/" + args.dataset + "/test_data.npy")
    ts_train = np.load(args.data_saving_path + "/" + args.dataset + "/train_ts.npy")
    ts_test = np.load(args.data_saving_path + "/" + args.dataset + "/ts_test.npy")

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
    for sub_path in args.saved_cdrom_path:
        sub_fold = os.listdir(sub_path + "/cd_rom")
        for sub in sub_fold:
            data = torch.load(
                sub_path + "/cd_rom/" + sub + "/best_model.trch",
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
    for sub_path in args.saved_dderom_path:
        sub_fold = os.listdir(sub_path + "/dde_rom")
        for sub in sub_fold:
            if has_subdirectory(sub_path + "/dde_rom/" + sub, "dde") :
                pod_basis = PODBasis(
                    path= sub_path + "/dde_rom/" + sub + "/dde/saved_data/"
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
                        sub_path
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


    ode_rom_testloss = []
    for sub_path in args.saved_oderom_path:
        sub_fold = os.listdir(sub_path + "/dde_rom")
        for sub in sub_fold:
            if has_subdirectory(sub_path + "/dde_rom/" + sub, "ode") :
                pod_basis = PODBasis(
                    path= sub_path + "/dde_rom/" + sub + "/ode/saved_data/"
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
                        sub_path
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

                ode_rom_testloss.append(
                    loss_fn(oderom_pred[:, :300], oderom_gt[:, :300]).item()
                )
                del pod_basis, ks_rom, oderom, trainer

    print('dde_rom_testloss', dde_rom_testloss)
    print('ode_rom_testloss',ode_rom_testloss)
    print("cd_rom_testloss", cd_rom_testloss)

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
