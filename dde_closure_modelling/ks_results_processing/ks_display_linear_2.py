import os
import random
import matplotlib.pyplot as plt
import numpy as np
import torch

from pydmd import DMD
import torch.nn as nn
from torchdde import RK4
from dde_closure_modelling.models import to_tensor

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

    saved_oderom_path = args.saved_oderom_path
    saved_dderom_path = args.saved_dderom_path
    random.shuffle(saved_dderom_path)
    random.shuffle(saved_oderom_path)

    sub_fold_dderom = os.listdir(saved_dderom_path[0] + "/dde_linear")
    sub_fold_oderom = os.listdir(saved_oderom_path[0] + "/dde_linear")
    random.shuffle(sub_fold_dderom)
    random.shuffle(sub_fold_oderom)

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

    for i in range(8):
        rdn_idx = np.random.randint(0, test_data.shape[0])
        prediction = []
        X0 = test_data[rdn_idx, 0].cpu().detach().numpy()
        for t in ts_test:
            new_X0 = dmd.predict(X0)
            prediction.append(new_X0)
            X0 = new_X0
        prediction = np.stack(prediction, axis=1)
        linear_model_pred = prediction.real.T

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
        diff2 = torch.abs(oderom_pred[rdn_idx] - oderom_gt[rdn_idx]).detach().numpy()

        maxi, mini = min(np.min(diff), np.min(diff2)), max(np.max(diff), np.max(diff2))
        colormap = plt.set_cmap("Spectral")
        plt.figure(figsize=(45, 35))
        plt.suptitle("Linear model predictions predictions")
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
        plt.imshow(linear_model_pred, extent=[0, 22, ts_aux[-1], ts_aux[0]])
        plt.colorbar(location="bottom")
        plt.subplot(2, 5, 4)
        plt.title("Diff ROM & Truth")
        plt.imshow(
            np.abs(dderom_gt[rdn_idx] - linear_model_pred[: dderom_gt.shape[1]]),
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
            oderom_pred[rdn_idx].detach().numpy(),
            extent=[0, 22, ts_test[-1], ts_test[0]],
        )
        plt.colorbar(location="bottom")
        plt.subplot(2, 5, 8)
        plt.title("ROM")
        plt.imshow(linear_model_pred, extent=[0, 22, ts_test[-1], ts_test[0]])
        plt.colorbar(location="bottom")
        plt.subplot(2, 5, 9)
        plt.title("Diff ROM & Truth")
        plt.imshow(
            np.abs(oderom_gt[rdn_idx] - linear_model_pred[: oderom_gt.shape[1]]),
            extent=[0, 22, ts_test[-1], ts_test[0]],
        )
        plt.colorbar(location="bottom")
        plt.subplot(2, 5, 10)
        plt.title("Diff ODE-ROM & Truth")
        plt.imshow(diff2, vmin=mini, vmax=maxi, extent=[0, 22, ts_test[-1], ts_test[0]])
        plt.colorbar(location="bottom")
        plt.savefig(args.output_path + f"/ks_ode_and_dde_linear_predictions_{i}.png")
        plt.close()
