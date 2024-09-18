import os
import random
import warnings

import argparse
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
from torchdde import RK4

from cd_rom_public.cd_rom import KS, rom
from dde_closure_modelling.data_generation import compare_statistics
from dde_closure_modelling.models import to_tensor
from dde_closure_modelling.models.garlerkin_rom import QuadraticGalerkinROM
from dde_closure_modelling.models.models import DDEROM, ODEROM
from dde_closure_modelling.models.parametric_ks import ParametricKS as PKS
from dde_closure_modelling.models.pod_basis import PODBasis
from dde_closure_modelling.trainer.dde_trainer import DDETrainer
from dde_closure_modelling.trainer.ode_trainer import ODETrainer


def filter_directories(directories, subdirectory_name):
    filtered_dirs = []
    for dir in directories:
        if os.path.isdir(dir + "/" + subdirectory_name):
            filtered_dirs.append(dir)
    return filtered_dirs


def filter_directories(directories, subdirectory_name):
    filtered_dirs = []

    for directory in directories:
        subdirectory_path = os.path.join(directory, subdirectory_name)
        if os.path.isdir(subdirectory_path):
            filtered_dirs.append(directory)

    return filtered_dirs


if __name__ == "__main__":
    matplotlib.use("Agg")
    warnings.filterwarnings("ignore")

    parser = argparse.ArgumentParser(description="Running node experiments")
    parser.add_argument("--data_saving_path", required=True)
    parser.add_argument(
        "--saved_oderom_path",
        nargs="+",
        type=str,
        help="A list of paths of the ODE ROM saved models to process",
    )
    parser.add_argument(
        "--saved_dderom_path",
        nargs="+",
        type=str,
        help="A list of paths of the DDE ROM saved models to process",
    )
    parser.add_argument(
        "--dataset",
        required=True,
        choices=["ks_rom"],
    )
    parser.add_argument("--delays", type=int, required=True)
    parser.add_argument("--nb_modes", type=int, required=True)
    parser.add_argument("--output_path", help="output path to save the images")
    args = parser.parse_args()

    nb_modes = args.nb_modes
    print(f"nb_modes {nb_modes}")

    font = {"size": 35}
    plt.rc("font", **font)
    np.random.seed(np.random.randint(0, 1000))

    device = "cpu"
    test_data = np.load(args.data_saving_path + "/" + args.dataset + "/test_data.npy")[
        :, :300
    ]
    ts_test = np.load(args.data_saving_path + "/" + args.dataset + "/ts_test.npy")[:300]
    ts_test = to_tensor(ts_test).to(device)
    dt = ts_test[1] - ts_test[0]
    loss_fn = torch.nn.MSELoss()

    saved_oderom_path = args.saved_oderom_path
    saved_dderom_path = args.saved_dderom_path
    random.shuffle(saved_dderom_path)
    random.shuffle(saved_oderom_path)

    sub_fold_dderom = os.listdir(saved_dderom_path[0] + "/dde_rom")
    sub_fold_oderom = os.listdir(saved_oderom_path[0] + "/dde_rom")

    sub_fold_dderom = [
        dir.split("/")[-1]
        for dir in filter_directories(
            [saved_dderom_path[0] + "/dde_rom/" + l for l in sub_fold_dderom], "dde"
        )
    ]
    sub_fold_oderom = [
        dir.split("/")[-1]
        for dir in filter_directories(
            [saved_dderom_path[0] + "/dde_rom/" + l for l in sub_fold_oderom], "ode"
        )
    ]

    random.shuffle(sub_fold_dderom)
    random.shuffle(sub_fold_oderom)

    pod_path = (
        saved_dderom_path[0] + "/dde_rom/" + sub_fold_dderom[0] + "/dde/saved_data/"
    )
    V = rom.PODBasis(path=pod_path)
    KS_system = KS.ParametricKS()

    a_test_data = to_tensor(V.reduce(test_data.reshape(-1, test_data.shape[-1]).T)).T
    a_test_data = a_test_data.reshape(test_data.shape[0], ts_test.shape[0], -1)
    a_test_data = a_test_data.to(device)

    idx = np.random.randint(0, len(sub_fold_dderom))

    ### loading DDE
    pod_basis = PODBasis(path=pod_path)
    param_ks = PKS()
    ks_rom = QuadraticGalerkinROM(pod_basis, param_ks)

    idx = np.random.randint(0, len(sub_fold_dderom))
    list_delays = torch.ones((args.delays,))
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

    dderom.load_state_dict(
        torch.load(
            saved_dderom_path[0]
            + "/dde_rom/"
            + sub_fold_dderom[0]
            + "/dde/saved_data/last_model.pt",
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

    oderom.load_state_dict(
        torch.load(
            saved_oderom_path[0]
            + "/dde_rom/"
            + sub_fold_oderom[0]
            + "/ode/saved_data/last_model.pt",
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

        reconstruct_oderom_pred = pod_basis.reconstruct(
            oderom_pred.cpu().detach().numpy()
        )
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
        reconstruct_dderom_pred = pod_basis.reconstruct(
            dderom_pred.cpu().detach().numpy()
        )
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

        reconstruct_a_test_data = pod_basis.reconstruct(
            a_test_data.cpu().detach().numpy()
        )
        print("reconstruct_a_test_data", reconstruct_a_test_data.shape)

        diff = np.abs(reconstruct_dderom_gt[rdn_idx] - reconstruct_dderom_pred[rdn_idx])
        diff2 = np.abs(
            reconstruct_oderom_gt[rdn_idx] - reconstruct_oderom_pred[rdn_idx]
        )

        mini, maxi = min(0, np.min(diff), np.min(diff2)), max(
            np.max(diff), np.max(diff2)
        )
        colormap = plt.set_cmap("Spectral")
        plt.figure(figsize=(45, 35))
        plt.subplot(2, 5, 1)
        plt.title("Ground Truth ")
        plt.imshow(
            reconstruct_dderom_gt[rdn_idx], extent=[0, 22, ts_test[-1], ts_test[0]]
        )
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
            reconstruct_dderom_rom_pred[rdn_idx],
            extent=[0, 22, ts_test[-1], ts_test[0]],
        )
        plt.colorbar(location="bottom")
        plt.subplot(2, 5, 4)
        plt.title(f"Diff ROM & Truth")
        plt.imshow(
            np.abs(
                reconstruct_a_test_data[rdn_idx] - reconstruct_dderom_rom_pred[rdn_idx]
            ),
            vmin=mini,
            vmax=maxi,
            extent=[0, 22, ts_test[-1], ts_test[0]],
        )
        plt.colorbar(location="bottom")
        plt.subplot(2, 5, 5)
        plt.title(f"Diff DDE-ROM & Truth ")
        plt.imshow(diff, vmin=mini, vmax=maxi, extent=[0, 22, ts_test[-1], ts_test[0]])
        plt.colorbar(
            location="bottom",
        )

        plt.subplot(2, 5, 6)
        plt.title("Ground Truth")
        plt.imshow(
            reconstruct_oderom_gt[rdn_idx], extent=[0, 22, ts_test[-1], ts_test[0]]
        )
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
            reconstruct_oderom_rom_pred[rdn_idx],
            extent=[0, 22, ts_test[-1], ts_test[0]],
        )
        plt.colorbar(location="bottom")
        plt.subplot(2, 5, 9)
        plt.title("Diff ROM & Truth")
        plt.imshow(
            np.abs(
                reconstruct_oderom_rom_pred[rdn_idx] - reconstruct_oderom_gt[rdn_idx]
            ),
            vmin=mini,
            vmax=maxi,
            extent=[0, 22, ts_test[-1], ts_test[0]],
        )
        plt.colorbar(location="bottom")
        plt.subplot(2, 5, 10)
        plt.title(f"Diff ODE-ROM & Truth ")
        plt.imshow(diff2, vmin=mini, vmax=maxi, extent=[0, 22, ts_test[-1], ts_test[0]])
        plt.colorbar(location="bottom")
        plt.tight_layout()
        plt.savefig(
            args.output_path
            + f"/ks_ode_and_dde_rom_{nb_modes}_modes_full_state_predictions_{i}.png"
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

            plt.title(r"$a_{:}$".format(j))
            plt.xlabel("t")
        plt.legend()
        plt.tight_layout()
        plt.savefig(
            args.output_path
            + "/ks_ode_and_dde_rom_{}_modes_predictions_{}.png".format(nb_modes, i)
        )
        plt.close()

        plt.figure(figsize=(35, 25))
        compare_statistics(
            a_test_data.detach().numpy(),
            oderom_pred.detach().numpy(),
            ["Truth", "ODE-ROM", "DDE-ROM"],
            dderom_pred.detach().numpy(),
        )
        plt.tight_layout()
        plt.savefig(
            args.output_path
            + "/ks_ode_and_dde_rom_{}_modes_pdf_{}.png".format(nb_modes, i)
        )
        plt.close()
