import argparse
import os
import warnings

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from cd_rom_public.cd_rom import KS, cdrom, rom, training_assets
from dde_closure_modelling.models import to_tensor

if __name__ == "__main__":
    matplotlib.use("Agg")
    warnings.filterwarnings("ignore")

    parser = argparse.ArgumentParser(description="Running node experiments")
    parser.add_argument("--seed", type=int, default=np.random.randint(0, 1000))
    parser.add_argument("--n_modes", type=int, default=10, required=False)
    parser.add_argument("--patience", type=int, required=True)
    parser.add_argument("--init_ts_length", type=int, required=True)
    parser.add_argument("--lr", type=float, required=True)
    parser.add_argument("--data_saving_path", required=True)
    parser.add_argument(
        "--dataset",
        choices=["ks_rom"],
    )
    args = parser.parse_args()
    np.random.seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_default_dtype(torch.float32)
    default_dir = os.environ["default_dir"]
    print("default_dir", default_dir)
    os.makedirs(default_dir, exist_ok=True)

    #### GENERATING DATA #####
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_data = np.load(args.data_saving_path + "/" + args.dataset + "/train_data.npy")
    ts_train = np.load(args.data_saving_path + "/" + args.dataset + "/train_ts.npy")
    val_data = np.load(args.data_saving_path + "/" + args.dataset + "/val_data.npy")
    ts_val = np.load(args.data_saving_path + "/" + args.dataset + "/ts_val.npy")
    test_data = np.load(args.data_saving_path + "/" + args.dataset + "/test_data.npy")
    ts_test = np.load(args.data_saving_path + "/" + args.dataset + "/ts_test.npy")


    ts_train = to_tensor(ts_train).to(device)
    ts_val = to_tensor(ts_val).to(device)
    ts_test = to_tensor(ts_test).to(device)
    dt = ts_train[1] - ts_train[0]

    print("finished generating data...")

    ##### plotting training data #####

    n_modes = args.n_modes
    snapshots = train_data.reshape(-1, train_data.shape[-1]).T
    V = rom.PODBasis(snapshots, n_modes)
    KS_system = KS.ParametricKS()

    a_train_data = to_tensor(V.reduce(snapshots)).T
    a_val_data = to_tensor(V.reduce(val_data.reshape(-1, val_data.shape[-1]).T)).T
    a_test_data = to_tensor(V.reduce(test_data.reshape(-1, test_data.shape[-1]).T)).T

    a_train_data = a_train_data.reshape(train_data.shape[0], ts_train.shape[0], -1)
    a_val_data = a_val_data.reshape(val_data.shape[0], ts_val.shape[0], -1)
    a_test_data = a_test_data.reshape(test_data.shape[0], ts_test.shape[0], -1)

    a_train_data = a_train_data.to(device)
    a_val_data = a_val_data.to(device)
    a_test_data = a_test_data.to(device)

    rdn_idx = np.random.randint(0, train_data.shape[0])
    reconstruction = V.reconstruct(V.reduce(train_data[rdn_idx].T)).T
    plt.subplot(1, 3, 1)
    plt.imshow(reconstruction, label="reconstruction")
    plt.colorbar(orientation="horizontal")
    plt.subplot(1, 3, 2)
    plt.imshow(train_data[rdn_idx], label="Truth")
    plt.colorbar(orientation="horizontal")
    plt.subplot(1, 3, 3)
    plt.imshow(np.abs(train_data[rdn_idx] - reconstruction), label="diff")
    plt.colorbar(orientation="horizontal")
    plt.savefig(default_dir + "/training_data.png", bbox_inches="tight", dpi=100)
    plt.close()

    KS_rom = rom.QuadraticGalerkinROM(V, KS_system)
    cd_rom = cdrom.CDROM(
        KS_rom,
        40,
        128,
        dt.cpu().numpy(),
        10 * dt.cpu().numpy(),
        default_substeps=1,
    )
    cd_rom = cd_rom.to(device)
    print(
        "CDROM params",
        sum(p.numel() for p in cd_rom.parameters() if p.requires_grad),
    )
    ret = KS_rom.integrate(
        a_train_data[rdn_idx, 0][None, ...].cpu().detach().numpy(),
        (ts_train[1] - ts_train[0]).item(),
        ts_train.shape[0] - 1,
        substeps=1,
    )[0]

    if ret.shape[-1] > 10:
        row, col = ret.shape[-1] // 5 + 1, 5
    else:
        row, col = ret.shape[-1] // 2 + 1, 2
    plt.subplot(row, col, 1)
    for i in range(ret.shape[-1]):
        plt.subplot(row, col, i + 1)
        plt.plot(
            ts_train.cpu().detach().numpy(),
            a_train_data[rdn_idx][:, i].cpu().detach().numpy(),
        )
        plt.plot(
            ts_train.cpu().detach().numpy(),
            ret[..., i],
            "--",
        )
        plt.title(r"$\alpha_{:}$".format(i))
        plt.xlabel("t")
    plt.tight_layout()
    plt.savefig(
        default_dir + "/uncorrected_rom_modes_prediction_example.png",
        bbox_inches="tight",
        dpi=100,
    )
    plt.close()

    lr, n_warmup, batch_size = args.lr, 30, 1024
    init_ts_length, nTmax_F = args.init_ts_length, ts_train.shape[0] - n_warmup
    tr_dataset = training_assets.TensorDatasetWrapper(
        a_train_data, init_ts_length, n_warmup
    )
    val_dataset = training_assets.TensorDatasetWrapper(
        a_val_data, init_ts_length, n_warmup
    )

    trainer = training_assets.Trainer(cd_rom, lr, default_dir + "/")
    trainer.train(
        init_ts_length,
        nTmax_F,
        dt,
        tr_dataset,
        val_dataset,
        batch_size=batch_size,
        validate_every=100,
        patience=args.patience,
        derivative_loss=False,
    )

    test_dataset = training_assets.TensorDatasetWrapper(
        a_test_data, ts_test.shape[0], n_warmup
    )
    test_loader = DataLoader(test_dataset, batch_size=batch_size)
    l = training_assets.evaluate_plot_prediction(
        test_loader,
        cd_rom,
        dt,
        ts_test.shape[0] - n_warmup,
        trainer.checkpoint_path + "test_modes_prediction.png",
        trainer.checkpoint_path + "test_prediction.png",
    )

    test_loss = (
        torch.mean(
            a_test_data[:, n_warmup : ts_test.shape[0], :n_modes]
            - torch.stack(l)[..., :n_modes]
        )
        ** 2
    ).item()
    print("Test loss", test_loss)
    torch.save(test_loss, trainer.checkpoint_path + "test_loss.pt")
