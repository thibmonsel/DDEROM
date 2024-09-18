import os
import random
import matplotlib.pyplot as plt
import numpy as np
import torch

from pydmd import DMD
import torch.nn as nn
from torchdde import RK4
from dde_closure_modelling.models import to_tensor

from torch.utils.data import DataLoader
from cd_rom_public.cd_rom import training_assets
from cd_rom_public.cd_rom.cdrom import LinearCDROM
from dde_closure_modelling.trainer.linear_dde_trainer import LinearDDETrainer
from dde_closure_modelling.trainer.linear_ode_trainer import LinearODETrainer
from dde_closure_modelling.models.models import DDELinearROM, ODELinearROM
import warnings
import argparse
import matplotlib


def filter_directories(directories, subdirectory_name):
    filtered_dirs = []
    for dir in directories:
        if os.path.isdir(dir + "/" + subdirectory_name):
            filtered_dirs.append(dir)
    return filtered_dirs


if __name__ == "__main__":
    matplotlib.use("Agg")
    warnings.filterwarnings("ignore")

    font = {"size": 35}
    plt.rc("font", **font)

    parser = argparse.ArgumentParser(description="Running node experiments")
    parser.add_argument("--data_saving_path", required=True)
    parser.add_argument(
        "--saved_dderom_path",
        nargs="+",
        type=str,
        help="A list of paths of the saved models to process",
    )
    parser.add_argument(
        "--saved_cdrom_path",
        nargs="+",
        type=str,
        help="A list of paths of the CD ROM saved models to process",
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
    parser.add_argument("--output_path", help="output path to save the images")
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

    saved_cdrom_path = args.saved_cdrom_path
    saved_oderom_path = args.saved_oderom_path
    saved_dderom_path = args.saved_dderom_path
    random.shuffle(saved_dderom_path)
    random.shuffle(saved_oderom_path)
    random.shuffle(saved_cdrom_path)

    sub_fold_dderom = os.listdir(saved_dderom_path[0] + "/dde_linear")
    sub_fold_oderom = os.listdir(saved_oderom_path[0] + "/dde_linear")
    sub_fold_cdrom = os.listdir(saved_cdrom_path[0] + "/cd_linear")
    random.shuffle(sub_fold_dderom)
    random.shuffle(sub_fold_oderom)
    random.shuffle(sub_fold_cdrom)

    sub_fold_dderom = [
        dir.split("/")[-1]
        for dir in filter_directories(
            [saved_dderom_path[0] + "/dde_linear/" + l for l in sub_fold_dderom], "dde"
        )
    ]
    sub_fold_oderom = [
        dir.split("/")[-1]
        for dir in filter_directories(
            [saved_dderom_path[0] + "/dde_linear/" + l for l in sub_fold_oderom], "ode"
        )
    ]

    idx = np.random.randint(0, len(sub_fold_dderom)) if len(sub_fold_dderom) > 1 else 0
    list_delays = torch.ones((args.delays,))
    width, depth, activation = 86, 4, nn.SiLU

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
            saved_dderom_path[0]
            + "/dde_linear/"
            + sub_fold_dderom[0]
            + "/dde/saved_data/last_model.pt",
            map_location=torch.device("cpu"),
        )
    )
    dderom = dderom.to(device)

    ### loading ODE Linear ROM ###
    ode_dmd_rom = ODELinearROM(
        dmd=dmd,
        in_size=test_data.shape[-1],
        out_size=test_data.shape[-1],
        width_size=width,
        depth=depth,
        dt=dt,
        activation=activation,
    )

    ode_dmd_rom.load_state_dict(
        torch.load(
            saved_oderom_path[0]
            + "/dde_linear/"
            + sub_fold_oderom[0]
            + "/ode/saved_data/last_model.pt",
            map_location=torch.device("cpu"),
        )
    )
    ode_dmd_rom = ode_dmd_rom.to(device)

    ### loading LinearCDROM ###
    n_warmup = 30
    cd_dmd_rom = LinearCDROM(
        dt,
        train_data.shape[-1],
        dmd,
        128,
        64,
        dt.numpy(),
        10 * dt.numpy(),
        default_substeps=1,
    )

    idx = np.random.randint(0, len(sub_fold_cdrom))

    data_load = torch.load(
        saved_cdrom_path[0] + "/cd_linear/" + sub_fold_cdrom[0] + "/best_model.trch",
        map_location=torch.device("cpu"),
    )
    cd_dmd_rom.load_state_dict(data_load["model_state"])
    cd_dmd_rom = cd_dmd_rom.to(device)

    loader = DataLoader(
        training_assets.TensorDatasetWrapper(
            test_data, ts_test.shape[0] - n_warmup, n_warmup
        ),
        batch_size=64,
        shuffle=False,
    )

    cd_dmd_rom.eval()
    cd_rom_pred_list, cd_rom_gt_list = [], []
    for i, (warmup_data, traj_data) in enumerate(loader):
        warmup_data, traj_data = warmup_data.to(device), traj_data.to(device)
        cd_rom_pred = cd_dmd_rom.integrate(
            warmup_data, dt, ts_test.shape[0] - n_warmup - 1
        )
        cd_rom_pred = cd_rom_pred[..., : cd_dmd_rom.z_size]
        cd_rom_pred_list.append(cd_rom_pred.cpu().detach())
        cd_rom_gt_list.append(traj_data)

    cd_rom_pred, cd_rom_gt = torch.concat(cd_rom_pred_list), torch.concat(
        cd_rom_gt_list
    )

    for k in range(8):
        rdn_idx = np.random.randint(0, test_data.shape[0])
        prediction = []
        X0 = test_data[rdn_idx, 0].cpu().detach().numpy()
        for t in ts_test:
            new_X0 = dmd.predict(X0)
            prediction.append(new_X0)
            X0 = new_X0
        prediction = np.stack(prediction, axis=1)
        linear_prediction = prediction.real.T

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

        ode_trainer = LinearODETrainer(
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
        diff2 = torch.abs(cd_rom_pred[rdn_idx] - cd_rom_gt[rdn_idx]).detach().numpy()
        diff3 = torch.abs(oderom_pred[rdn_idx] - oderom_gt[rdn_idx]).detach().numpy()

        mini, maxi = min(np.min(diff), np.min(diff2), np.min(diff3)), max(
            np.max(diff), np.max(diff2), np.max(diff3)
        )
        colormap = plt.set_cmap("Spectral")
        plt.figure(figsize=(35, 25))
        plt.subplot(3, 5, 1)
        plt.title("Ground Truth")
        plt.imshow(dderom_gt[rdn_idx], extent=[0, 22, ts_aux[-1], ts_aux[0]])
        plt.colorbar(location="bottom")
        plt.subplot(3, 5, 2)
        plt.title("Linear Model with DDE correction")
        plt.imshow(
            dderom_pred[rdn_idx].detach().numpy(), extent=[0, 22, ts_aux[-1], ts_aux[0]]
        )
        plt.colorbar(location="bottom")
        plt.subplot(3, 5, 3)
        plt.title("Linear Model")
        plt.imshow(linear_prediction, extent=[0, 22, ts_aux[-1], ts_aux[0]])
        plt.colorbar(location="bottom")
        plt.subplot(3, 5, 4)
        plt.title("Diff Linear Model & Truth")
        plt.imshow(
            np.abs(dderom_gt[rdn_idx] - linear_prediction[: dderom_gt.shape[1]]),
            vmin=mini,
            vmax=maxi,
            extent=[0, 22, ts_aux[-1], ts_aux[0]],
        )
        plt.colorbar(location="bottom")
        plt.subplot(3, 5, 5)
        plt.title("Diff Linear Model with DDE correction & Truth")
        plt.imshow(diff, vmin=mini, vmax=maxi, extent=[0, 22, ts_aux[-1], ts_aux[0]])
        plt.colorbar(
            location="bottom",
        )

        plt.subplot(3, 5, 6)
        plt.title("Ground Truth")
        plt.imshow(cd_rom_gt[rdn_idx], extent=[0, 22, ts_test[-1], ts_test[0]])
        plt.colorbar(location="bottom")
        plt.subplot(3, 5, 7)
        plt.title("Linear Model with CD correction")
        plt.imshow(cd_rom_pred[rdn_idx], extent=[0, 22, ts_test[-1], ts_test[0]])
        plt.colorbar(location="bottom")
        plt.subplot(3, 5, 8)
        plt.title("Linear Model")
        plt.imshow(linear_prediction, extent=[0, 22, ts_test[-1], ts_test[0]])
        plt.colorbar(location="bottom")
        plt.subplot(3, 5, 9)
        plt.title("Diff Linear Model & Truth")
        plt.imshow(
            diff2,
            extent=[0, 22, ts_test[-1], ts_test[0]],
            vmin=mini,
            vmax=maxi,
        )
        plt.colorbar(location="bottom")
        plt.subplot(3, 5, 10)
        plt.title("Diff Linear Model with CD correction & Truth")
        plt.imshow(diff2, vmin=mini, vmax=maxi, extent=[0, 22, ts_test[-1], ts_test[0]])
        plt.colorbar(location="bottom")

        plt.subplot(3, 5, 11)
        plt.title("Ground Truth")
        plt.imshow(oderom_gt[rdn_idx], extent=[0, 22, ts_test[-1], ts_test[0]])
        plt.colorbar(location="bottom")
        plt.subplot(3, 5, 12)
        plt.title("Linear Model with ODE correction")
        plt.imshow(
            oderom_pred[rdn_idx].detach().numpy(),
            extent=[0, 22, ts_test[-1], ts_test[0]],
        )
        plt.colorbar(location="bottom")
        plt.subplot(3, 5, 13)
        plt.title("Linear Model")
        plt.imshow(linear_prediction, extent=[0, 22, ts_test[-1], ts_test[0]])
        plt.colorbar(location="bottom")
        plt.subplot(3, 5, 14)
        plt.title("Diff Linear Model & Truth")
        plt.imshow(
            np.abs(oderom_gt[rdn_idx] - linear_prediction[: oderom_gt.shape[1]]),
            vmin=mini,
            vmax=maxi,
            extent=[0, 22, ts_test[-1], ts_test[0]],
        )
        plt.colorbar(location="bottom")
        plt.subplot(3, 5, 15)
        plt.title("Diff Linear Model with ODE correction & Truth")
        plt.imshow(diff3, vmin=mini, vmax=maxi, extent=[0, 22, ts_test[-1], ts_test[0]])
        plt.colorbar(location="bottom")
        plt.savefig(
            args.output_path + f"/ks_cd_and_dde_and_ode_linear_predictions_{k}.png"
        )
        plt.close()
