import argparse
import os
import warnings

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader
from pydmd import DMD

from cd_rom_public.cd_rom import training_assets
from cd_rom_public.cd_rom.cdrom import LinearCDROM
from dde_closure_modelling.models import to_tensor

if __name__ == "__main__":
    matplotlib.use("Agg")
    warnings.filterwarnings("ignore")

    parser = argparse.ArgumentParser(description="Running node experiments")
    parser.add_argument("--seed", type=int, default=np.random.randint(0, 1000))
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

    # Computing train DMD
    X = train_data[:, :-1].reshape(-1, 128).T
    Y = train_data[:, 1:].reshape(-1, 128).T
    dmd = DMD(svd_rank=40).fit(X, Y)

    print("finished generating data...")
    ts_train = to_tensor(ts_train).to(device)
    ts_val = to_tensor(ts_val).to(device)
    ts_test = to_tensor(ts_test).to(device)
    dt = ts_train[1] - ts_train[0]
    dt = dt.to(device)

    train_data = to_tensor(train_data).to(device)
    val_data = to_tensor(val_data).to(device)
    test_data = to_tensor(test_data).to(device)

    rdn_idx = np.random.randint(0, train_data.shape[0])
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
    print(cd_dmd_rom)
    cd_dmd_rom = cd_dmd_rom.to(device)

    print(
        "LinearCDROM params",
        sum(p.numel() for p in cd_dmd_rom.parameters() if p.requires_grad),
    )

    ##### plotting training data #####
    prediction = []
    X0 = train_data[rdn_idx, 0].cpu().detach().numpy()
    for t in ts_train:
        new_X0 = dmd.predict(X0)
        prediction.append(new_X0)
        X0 = new_X0
    prediction = np.stack(prediction, axis=1)

    plt.subplot(1, 3, 1)
    plt.imshow(prediction.real.T, label="Linear Rollout Prediction")
    plt.colorbar(orientation="horizontal")
    plt.subplot(1, 3, 2)
    plt.imshow(train_data[rdn_idx].cpu().detach(), label="Truth")
    plt.colorbar(orientation="horizontal")
    plt.subplot(1, 3, 3)
    plt.imshow(
        np.abs(train_data[rdn_idx].cpu().detach().numpy() - prediction.real.T),
        label="diff",
    )
    plt.colorbar(orientation="horizontal")
    plt.savefig(default_dir + "/training_data.png", bbox_inches="tight", dpi=100)
    plt.close()
    lr, n_warmup, batch_size = args.lr, 30, 1024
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
        test_data, ts_test.shape[0], n_warmup
    )
    test_loader = DataLoader(test_dataset, batch_size=batch_size)
    l = training_assets.evaluate_plot_prediction_linear(
        test_loader,
        cd_dmd_rom,
        dt,
        ts_test.shape[0] - n_warmup,
        trainer.checkpoint_path + "test_prediction.png",
    )

    test_loss = (
        torch.mean(test_data[:, n_warmup : ts_test.shape[0]] - torch.stack(l)) ** 2
    ).item()
    print("Test loss", test_loss)
    torch.save(test_loss, trainer.checkpoint_path + "test_loss.pt")
