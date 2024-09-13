import argparse
import os
import warnings

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from pydmd import DMD

from cd_rom_public.cd_rom import training_assets
from cd_rom_public.cd_rom.cdrom import LinearCDROMKol
from dde_closure_modelling.models import to_tensor

import matplotlib
import matplotlib.pyplot as plt

if __name__ == "__main__":
    matplotlib.use("Agg")
    warnings.filterwarnings("ignore")

    parser = argparse.ArgumentParser(description="Running node experiments")
    parser.add_argument("--seed", type=int, default=np.random.randint(0, 1000))
    parser.add_argument("--patience", type=int, required=True)
    parser.add_argument("--init_ts_length", type=int, required=True)
    parser.add_argument("--lr", type=float, required=True)
    parser.add_argument("--data_saving_path", required=True)
    parser.add_argument("--delays", required=False)

    parser.add_argument(
        "--dataset",
        required=True,
        choices=["kolmogorov/grid_32"],
    )
    args = parser.parse_args()
    np.random.seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_default_dtype(torch.float32)
    default_dir = os.environ["default_dir"]

    #### GENERATING DATA #####
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data = np.load(args.data_saving_path + "/" + args.dataset + "/data.npy")
    ts_train = np.load(args.data_saving_path + "/" + args.dataset + "/ts.npy")
    train_idx, val_idx, test_idx = (
        torch.load(args.data_saving_path + "/" + args.dataset + "/train_indices_1.pt"),
        torch.load(args.data_saving_path + "/" + args.dataset + "/val_indices_1.pt"),
        torch.load(args.data_saving_path + "/" + args.dataset + "/test_indices_1.pt"),
    )

    train_data, val_data, test_data = data[train_idx], data[val_idx], data[test_idx]
    print(train_data.shape, val_data.shape, test_data.shape)

    dt = ts_train[1] - ts_train[0]

    print("finished generating data...")

    # Computing train DMD
    X = train_data[:, :-1].reshape(-1, train_data.shape[-1] ** 2).T
    Y = train_data[:, 1:].reshape(-1, train_data.shape[-1] ** 2).T
    dmd = DMD(svd_rank=64, forward_backward=True).fit(X, Y)

    A = torch.linalg.multi_dot(
        [
            to_tensor(dmd.modes),
            to_tensor(torch.diag(torch.log(to_tensor(dmd.eigs))) / dt),
            torch.linalg.pinv(to_tensor(dmd.modes)),
        ]
    )
    A = A.real.to(device)

    ts_train = to_tensor(ts_train).to(device)
    ts_test = to_tensor(ts_train).to(device)

    train_data = to_tensor(train_data).to(device)
    val_data = to_tensor(val_data).to(device)
    test_data = to_tensor(test_data).to(device)

    rdn_idx = np.random.randint(0, train_data.shape[0])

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
    print(cd_dmd_rom)
    cd_dmd_rom = cd_dmd_rom.to(device)

    print(
        "LinearCDROMKol params",
        sum(p.numel() for p in cd_dmd_rom.parameters() if p.requires_grad),
    )

    ##### plotting training data #####
    l = []
    X0 = train_data[rdn_idx, 0].cpu().detach().numpy().reshape(-1)
    for t in ts_train:
        new_X0 = dmd.predict(X0)
        l.append(new_X0.reshape(train_data.shape[-2], train_data.shape[-1]))
        X0 = new_X0
    l = np.stack(l, axis=0)

    plt.subplot(1, 3, 1)
    plt.imshow(l.real[0], label="Linear Rollout Prediction")
    plt.colorbar(orientation="horizontal")
    plt.subplot(1, 3, 2)
    plt.imshow(train_data[rdn_idx, 0].cpu().detach(), label="Truth")
    plt.colorbar(orientation="horizontal")
    plt.subplot(1, 3, 3)
    plt.imshow(
        np.abs(train_data[rdn_idx, 0].cpu().detach().numpy() - l.real[0]), label="diff"
    )
    plt.colorbar(orientation="horizontal")
    plt.legend()
    plt.savefig(default_dir + "/training_data.png", bbox_inches="tight", dpi=100)
    plt.close()

    lr, n_warmup, batch_size = args.lr, 10, 16
    init_ts_length, nTmax_F = args.init_ts_length, ts_train.shape[0] - n_warmup
    tr_dataset = training_assets.TensorDatasetWrapper(
        train_data, init_ts_length, n_warmup
    )
    val_dataset = training_assets.TensorDatasetWrapper(
        val_data, init_ts_length, n_warmup
    )

    trainer = training_assets.Trainer(cd_dmd_rom, lr, default_dir + "/")
    trainer.train(
        init_ts_length,
        nTmax_F,
        dt,
        tr_dataset,
        val_dataset,
        batch_size=batch_size,
        validate_every=1,
        patience=args.patience,
        derivative_loss=False,
    )

    test_dataset = training_assets.TensorDatasetWrapper(
        test_data, ts_train.shape[0], n_warmup
    )
    test_loader = DataLoader(test_dataset, batch_size=batch_size)
    l = training_assets.evaluate_plot_prediction_dmd(
        test_loader,
        cd_dmd_rom,
        dt,
        ts_train.shape[0] - n_warmup,
        trainer.checkpoint_path + "test_prediction.png",
    )

    loss_fn = nn.MSELoss()
    test_loss = loss_fn(
        test_data[:, n_warmup : ts_test.shape[0]], torch.concat(l, dim=0)[:, :, 0, ...]
    ).item()
    print("Test loss", test_loss)
    torch.save(test_loss, trainer.checkpoint_path + "test_loss.pt")
