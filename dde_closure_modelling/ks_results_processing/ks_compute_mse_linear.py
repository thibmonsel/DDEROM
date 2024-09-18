import os
from torch.utils.data import DataLoader
import numpy as np
import torch
from dde_closure_modelling.models.models import to_tensor
from pydmd import DMD
from cd_rom_public.cd_rom.cdrom import LinearCDROM
from cd_rom_public.cd_rom import training_assets

from torchdde import RK4
from dde_closure_modelling.trainer.linear_dde_trainer import LinearDDETrainer
from dde_closure_modelling.trainer.linear_ode_trainer import LinearODETrainer
from dde_closure_modelling.models.models import DDELinearROM, ODELinearROM
import pandas as pd
import warnings
import argparse
import matplotlib


def has_subdirectory(path, sub_directory_name):
    subdirectory_path = os.path.join(path, sub_directory_name)
    return os.path.isdir(subdirectory_path)


if __name__ == "__main__":
    matplotlib.use("Agg")
    torch.set_default_dtype(torch.float32)
    warnings.filterwarnings("ignore")

    parser = argparse.ArgumentParser(description="Running node experiments")
    parser.add_argument("--data_saving_path", required=True)
    parser.add_argument(
        "--saved_cdrom_path",
        nargs="+",
        type=str,
        help="A list of paths of the CD ROM saved models to process",
    )
    parser.add_argument(
        "--saved_dderom_path",
        nargs="+",
        type=str,
        help="A list of paths of the DDE ROM saved models to process",
    )
    parser.add_argument(
        "--saved_oderom_path",
        nargs="+",
        type=str,
        help="A list of paths of the ODE ROM saved models to process",
    )
    parser.add_argument(
        "--dataset",
        required=True,
        choices=["ks_rom"],
    )
    parser.add_argument("--delays", type=int, required=True)
    args = parser.parse_args()

    device = "cpu"
    loss_fn = torch.nn.MSELoss()

    train_data = np.load(args.data_saving_path + "/" + args.dataset + "/train_data.npy")
    test_data = np.load(args.data_saving_path + "/" + args.dataset + "/test_data.npy")[
        :, :300
    ]
    ts_train = np.load(args.data_saving_path + "/" + args.dataset + "/train_ts.npy")
    ts_test = np.load(args.data_saving_path + "/" + args.dataset + "/ts_test.npy")[:300]

    test_data = to_tensor(test_data).to(device)
    ts_train = to_tensor(ts_train).to(device)
    ts_test = to_tensor(ts_test).to(device)

    dt = ts_train[1] - ts_train[0]
    X = train_data[:, :-1].reshape(-1, 128).T
    Y = train_data[:, 1:].reshape(-1, 128).T
    dmd = DMD(svd_rank=40).fit(X, Y)

    n_warmup = 30
    cd_rom_testloss = []
    for sub_path in args.saved_cdrom_path:
        sub_fold = os.listdir(sub_path + "/cd_linear/")
        for sub in sub_fold:
            data = torch.load(
                sub_path + "/cd_linear/" + sub + "/best_model.trch",
                map_location=torch.device("cpu"),
            )

            cd_dmd_rom = LinearCDROM(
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

    dde_rom_testloss = []
    for sub_path in args.saved_dderom_path:
        sub_fold = os.listdir(sub_path + "/dde_linear")
        for sub in sub_fold:
            if has_subdirectory(sub_path + "/dde_linear/" + sub, "dde"):
                list_delays = torch.ones((args.delays,))
                width, depth, activation = 86, 4, torch.nn.SiLU
                dderom = DDELinearROM(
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
                        sub_path
                        + "/dde_linear/"
                        + sub
                        + "/dde/saved_data/best_model.pt",
                        map_location=torch.device("cpu"),
                    )
                )
                dderom = dderom.to(device)

                trainer = LinearDDETrainer(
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

    ode_rom_testloss = []
    for sub_path in args.saved_oderom_path:
        sub_fold = os.listdir(sub_path + "/dde_linear")
        for sub in sub_fold:
            if has_subdirectory(sub_path + "/dde_linear/" + sub, "ode"):
                width, depth, activation = 86, 4, torch.nn.SiLU
                oderom = ODELinearROM(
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
                        sub_path
                        + "/dde_linear/"
                        + sub
                        + "/ode/saved_data/last_model.pt",
                        map_location=torch.device("cpu"),
                    )
                )
                oderom = oderom.to(device)

                trainer = LinearODETrainer(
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

    print("dde_rom_testloss", dde_rom_testloss)
    print("ode_rom_testloss", ode_rom_testloss)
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
        "loss_values": [cd_rom_testloss, ode_rom_testloss, dde_rom_testloss],
    }
    # Create DataFrame
    df = pd.DataFrame(data)
    print(df)
