import os

import numpy as np
import torch
from dde_closure_modelling.models.models import to_tensor
from pydmd import DMD
from torchdde import RK4
from dde_closure_modelling.trainer.dmd_dde_trainer import DMDDDETrainer
from dde_closure_modelling.trainer.dmd_ode_trainer import DMDODETrainer
from dde_closure_modelling.models.models import ODE_DMDROM_NS, DDE_DMDROM_NS
from cd_rom_public.cd_rom.cdrom import LinearCDROMKol
from cd_rom_public.cd_rom import training_assets
from torch.utils.data import DataLoader

import random
import matplotlib.pyplot as plt
import seaborn as sns
import torch.nn as nn
from functorch.experimental import replace_all_batch_norm_modules_
import argparse
import matplotlib
import warnings

if __name__ == "__main__":
    matplotlib.use("Agg")
    warnings.filterwarnings("ignore")

    parser = argparse.ArgumentParser(description="Running node experiments")
    parser.add_argument("--data_saving_path", required=True)
    parser.add_argument(
        "--saved_oderom_path",
        nargs="+",
        type=str,
        help="A list of paths of the saved ODE ROM models to process",
    )
    parser.add_argument(
        "--saved_dderom_path",
        nargs="+",
        type=str,
        help="A list of paths of the saved DDE ROM models to process",
    )
    parser.add_argument(
        "--saved_cdrom_path",
        nargs="+",
        type=str,
        help="A list of paths of the CD ROM saved models to process",
    )
    parser.add_argument("--output_path", help="output path to save the images")
    parser.add_argument(
        "--dataset",
        required=True,
        choices=["kolmogorov/grid_32", "kolmogorov_32_2"],
    )
    parser.add_argument("--delays", type=int, required=True)
    args = parser.parse_args()

    device = "cpu"
    loss_fn = torch.nn.MSELoss()

    data = np.load(args.data_saving_path + "/" + args.dataset + "/data.npy")
    ts_train = np.load(args.data_saving_path + "/" + args.dataset + "/ts.npy")
    train_idx, val_idx, test_idx = (
        torch.load(args.data_saving_path + "/" + args.dataset + "/train_indices_1.pt"),
        torch.load(args.data_saving_path + "/" + args.dataset + "/val_indices_1.pt"),
        torch.load(args.data_saving_path + "/" + args.dataset + "/test_indices_1.pt"),
    )

    train_data, val_data, test_data = data[train_idx], data[val_idx], data[test_idx]

    dt = ts_train[1] - ts_train[0]
    X = train_data[:, :-1].reshape(-1, test_data.shape[-1] ** 2).T
    Y = train_data[:, 1:].reshape(-1, test_data.shape[-1] ** 2).T
    dmd = DMD(svd_rank=64, forward_backward=True).fit(X, Y)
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
    ts_test = to_tensor(ts_train).to(device)

    list_delays = torch.ones((args.delays,))
    dderom = DDE_DMDROM_NS(
        delays=list_delays,
        A=A,
        hidden_channels=hidden_channels,
        activation=nn.SiLU,
    )
    replace_all_batch_norm_modules_(dderom)

    idx = np.random.randint(0, len(args.saved_dderom_path))
    dderom_path = [
        os.path.join(args.saved_dderom_path[idx] + "/ns_dderom_dmd/", o)
        for o in os.listdir(args.saved_dderom_path[idx] + "/ns_dderom_dmd/")
        if os.path.isdir(
            os.path.join(args.saved_dderom_path[idx] + "/ns_dderom_dmd/", o)
        )
    ]
    random.shuffle(dderom_path)

    dderom.load_state_dict(
        torch.load(
            dderom_path[0] + "/dde/saved_data/last_model.pt",
            map_location=torch.device("cpu"),
        )
    )
    ### loading ODE DMD ROM ###
    ode_dmd_rom = ODE_DMDROM_NS(
        A=A,
        hidden_channels=hidden_channels,
        activation=nn.SiLU,
    )
    replace_all_batch_norm_modules_(ode_dmd_rom)

    ode_dmd_rom = ode_dmd_rom.to(device)

    ode_dmd_rom_path = [
        os.path.join(args.saved_oderom_path[idx] + "/ns_dderom_dmd/", o)
        for o in os.listdir(args.saved_oderom_path[idx] + "/ns_dderom_dmd/")
        if os.path.isdir(
            os.path.join(args.saved_oderom_path[idx] + "/ns_dderom_dmd/", o)
        )
    ]
    random.shuffle(ode_dmd_rom_path)

    ode_dmd_rom.load_state_dict(
        torch.load(
            ode_dmd_rom_path[0] + "/ode/saved_data/last_model.pt",
            map_location=torch.device("cpu"),
        )
    )

    mem_channel_size, hidden_channels = 6, 32
    cd_dmd_rom = LinearCDROMKol(
        A,
        train_data.shape[1:],
        hidden_channels,
        mem_channel_size,
        dt,
        10 * dt,
        default_substeps=1,
        activation=nn.SiLU,
    )
    cd_dmd_rom = cd_dmd_rom.to(device)

    cd_dmd_rom_path = [
        os.path.join(args.saved_cdrom_path[idx] + "/ns_cdrom_dmd/", o)
        for o in os.listdir(args.saved_cdrom_path[idx] + "/ns_cdrom_dmd/")
        if os.path.isdir(os.path.join(args.saved_cdrom_path[idx] + "/ns_cdrom_dmd/", o))
    ]
    random.shuffle(cd_dmd_rom_path)

    data_load = torch.load(
        cd_dmd_rom_path[0] + "/last_model.trch",
        map_location=torch.device("cpu"),
    )
    cd_dmd_rom.load_state_dict(data_load["model_state"])
    cd_dmd_rom = cd_dmd_rom.to(device)

    loader = DataLoader(
        training_assets.TensorDatasetWrapper(
            test_data, ts_test.shape[0] - n_warmup, n_warmup
        ),
        batch_size=16,
        shuffle=False,
    )

    cd_dmd_rom.eval()
    cd_rom_pred_list, cd_rom_gt_list = [], []
    for i, (warmup_data, traj_data) in enumerate(loader):
        warmup_data, traj_data = warmup_data.to(device), traj_data.to(device)
        cd_rom_pred = cd_dmd_rom.integrate(
            warmup_data, dt, ts_test.shape[0] - n_warmup - 1
        )
        cd_rom_pred = cd_rom_pred[:, :, 0]
        cd_rom_pred_list.append(cd_rom_pred.cpu().detach())
        cd_rom_gt_list.append(traj_data)

    cd_rom_pred, cd_rom_gt = torch.concat(cd_rom_pred_list), torch.concat(
        cd_rom_gt_list
    )

    bool_ar = ts_test > max(dderom.delays) + (ts_test[1] - ts_test[0])
    delay_idx = bool_ar.nonzero()[0] + 1

    nb_frames = 5
    ts_idx = ts_test.shape[0] // (nb_frames + 1)

    for j in range(8):
        rdn_idx = np.random.randint(0, test_data.shape[0])

        prediction = []
        X0 = test_data[rdn_idx, delay_idx - 1].flatten()
        prediction.append(test_data[rdn_idx, delay_idx - 1])
        for t in ts_train[delay_idx:]:
            new_X0 = dmd.predict(X0)
            prediction.append(new_X0.reshape(test_data[rdn_idx, delay_idx].shape))
            X0 = new_X0
        dmd_pred = np.stack(prediction, axis=0).real.squeeze(1)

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
            ts_test[delay_idx - 1 :],
            test_data[:, delay_idx - 1 :],
            ts_test.shape[0],
            False,
        )

        diff = torch.abs(dderom_pred[rdn_idx] - dderom_gt[rdn_idx]).detach().numpy()
        diff2 = torch.abs(oderom_pred[rdn_idx] - oderom_gt[rdn_idx]).detach().numpy()
        diff3 = torch.abs(cd_rom_pred[rdn_idx] - cd_rom_gt[rdn_idx]).detach().numpy()

        mini, maxi = min(np.min(diff), np.min(diff2), np.min(diff3)), max(
            np.max(diff), np.max(diff2), np.max(diff3)
        )
        my_cmap = sns.color_palette("icefire", as_cmap=True)

        font = {"size": 35}
        plt.rc("font", **font)
        cols = [f"t={ts_train[(i+1) * ts_idx]:.3e}s" for i in range(nb_frames)] + [
            f"{ts_train[-1]:.3e}s"
        ]
        rows = ["Grounth Truth", "Linear model", "DDE", "ODE", "CD"]

        fig, axes = plt.subplots(nrows=len(rows), ncols=nb_frames, figsize=(35, 35))

        for k in range(len(axes)):
            if k == 0 :
                for ax, col in zip(axes[k], cols):
                    ax.set_title(col, fontsize=1.5 * 32)

        for ax, row in zip(axes[:, 0], rows):
            ax.set_ylabel(row, rotation=90, fontsize=1.5 * 32)

        mini0, maxi0 = dderom_gt[rdn_idx, idx].min(), dderom_gt[rdn_idx, idx].max()
        for i in range(nb_frames):
            idx = (i + 1) * ts_idx

            img1 = axes[0, i].imshow(dderom_gt[rdn_idx, idx], cmap=my_cmap)
            plt.colorbar(img1, ax=axes[0, i], vmin=mini0, vmax=maxi0, orientation="horizontal")

            img2 = axes[1, i].imshow(dmd_pred[idx], cmap=my_cmap)
            plt.colorbar(img2, ax=axes[1, i], , vmin=mini0, vmax=maxi0, orientation="horizontal")

            img3 = axes[2, i].imshow(
                dderom_pred[rdn_idx, idx].detach().numpy(), cmap=my_cmap
            )
            plt.colorbar(img3, ax=axes[2, i], vmin=mini0, vmax=maxi0,orientation="horizontal")

            img4 = axes[3, i].imshow(
                oderom_pred[rdn_idx, idx].detach().numpy(), cmap=my_cmap
            )
            plt.colorbar(img4, ax=axes[3, i], vmin=mini0, vmax=maxi0, orientation="horizontal")

            img5 = axes[4, i].imshow(
                cd_rom_pred[rdn_idx, idx].detach().numpy(), cmap=my_cmap
            )
            plt.colorbar(img5, ax=axes[4, i], vmin=mini0, vmax=maxi0, orientation="horizontal")

        plt.tight_layout()
        plt.savefig(args.output_path + f"/kolmogorov_flow_linear_predictions_{j}.png")
        plt.close()

        rows = [
            "Grounth Truth",
            "Diff GT & ROM",
            "Diff GT & DDE",
            "Diff GT & ODE",
            "Diff GT & CD"
        ]
        fig, axes = plt.subplots(nrows=len(rows), ncols=nb_frames, figsize=(35, 35))

        for k in range(len(axes)):
            if k == 0 :
                for ax, col in zip(axes[k], cols):
                    ax.set_title(col, fontsize=1.5 * 32)
                    
        for ax, row in zip(axes[:, 0], rows):
            ax.set_ylabel(row, rotation=90, fontsize=1.5 * 32)

        for i in range(nb_frames):
            idx = (i + 1) * ts_idx

            img1 = axes[0, i].imshow(dderom_gt[rdn_idx, idx], cmap=my_cmap)
            plt.colorbar(img1, ax=axes[0, i], orientation="horizontal")

            img2 = axes[1, i].imshow(
                (torch.tensor(dmd_pred[idx]) - dderom_pred[rdn_idx, idx])
                .abs()
                .detach()
                .numpy(),
                cmap=my_cmap,
                vmin=mini,
                vmax=maxi,
            )
            plt.colorbar(img2, ax=axes[1, i], orientation="horizontal")

            img3 = axes[2, i].imshow(
                (dderom_gt[rdn_idx, idx] - dderom_pred[rdn_idx, idx])
                .abs()
                .detach()
                .numpy(),
                cmap=my_cmap,
                vmin=mini,
                vmax=maxi,
            )
            plt.colorbar(img3, ax=axes[2, i], orientation="horizontal")

            img4 = axes[3, i].imshow(
                (oderom_gt[rdn_idx, idx] - oderom_pred[rdn_idx, idx])
                .abs()
                .detach()
                .numpy(),
                cmap=my_cmap,
                vmin=mini,
                vmax=maxi,
            )
            plt.colorbar(img4, ax=axes[3, i], orientation="horizontal")

            img5 = axes[4, i].imshow(
                (cd_rom_pred[rdn_idx, idx] - cd_rom_gt[rdn_idx, idx])
                .abs()
                .detach()
                .numpy(),
                cmap=my_cmap,
                vmin=mini,
                vmax=maxi,
            )
            plt.colorbar(img4, ax=axes[4, i], orientation="horizontal")

        plt.tight_layout()
        plt.savefig(
            args.output_path + f"/kolmogorov_flow_linear_diff_predictions_{j}.png"
        )
        plt.close()
