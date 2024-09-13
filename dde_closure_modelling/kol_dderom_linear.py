import argparse
import json
import os
import warnings

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from pydmd import DMD
from torchdde import RK4
from dde_closure_modelling.models.models import ODELinearROMKol, DDELinearROMKol
from dde_closure_modelling.trainer.linear_dde_trainer import LinearDDETrainer
from dde_closure_modelling.trainer.linear_ode_trainer import LinearODETrainer
from dde_closure_modelling.models import to_tensor
from functorch.experimental import replace_all_batch_norm_modules_

if __name__ == "__main__":
    matplotlib.use("Agg")
    warnings.filterwarnings("ignore")

    parser = argparse.ArgumentParser(description="Running node experiments")
    parser.add_argument("--seed", type=int, default=np.random.randint(0, 1000))
    parser.add_argument("--patience", type=int, required=True)
    parser.add_argument("--delays", type=int, required=True)
    parser.add_argument("--init_ts_length", type=int, required=True)
    parser.add_argument("--lr", type=float, required=True)
    parser.add_argument("--data_saving_path", required=True)
    parser.add_argument(
        "--model",
        required=True,
        choices=["dde", "ode"],
    )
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
    print("default_dir", default_dir)
    os.makedirs(default_dir, exist_ok=True)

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
    print(train_data.shape, val_data.shape, test_data.shape, ts_train.shape)

    dt = ts_train[1] - ts_train[0]

    print("finished loading data...")

    # Computing train DMD
    X = train_data[:, :-1].reshape(-1, train_data.shape[-1] ** 2).T
    Y = train_data[:, 1:].reshape(-1, train_data.shape[-1] ** 2).T
    dmd = DMD(svd_rank=64, forward_backward=True).fit(X, Y)
    del X, Y

    A = torch.linalg.multi_dot(
        [
            to_tensor(dmd.modes),
            to_tensor(torch.diag(torch.log(to_tensor(dmd.eigs))) / dt),
            torch.linalg.pinv(to_tensor(dmd.modes)),
        ]
    )
    A = A.real.to(device)
    print("finished dmd algorithm ...")

    ts_train = to_tensor(ts_train).to(device)
    ts_test = ts_train

    train_data = to_tensor(train_data).to(device)
    val_data = to_tensor(val_data).to(device)
    test_data = to_tensor(test_data).to(device)

    batch_size = 16
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False)

    print("TRAINNING DDE")

    nb_delay = args.delays
    min_delay, max_delay = (
        ts_train[4],
        ts_train[5],
    )

    list_delays = (min_delay - max_delay) * torch.rand(
        (nb_delay,), device=device
    ) + max_delay
    list_delays = list_delays.to(device)
    print("Init delays", list_delays)

    lr, init_ts_length, max_epochs, validate_every, patience = (
        args.lr,
        args.init_ts_length,
        100000,
        1,
        args.patience,
    )
    hidden_channels = 32
    if args.model == "dde" :
        dderom = DDELinearROMKol(
            delays=list_delays,
            A=A,
            hidden_channels=hidden_channels,
            activation=nn.SiLU,    
        )
        replace_all_batch_norm_modules_(dderom)

        dderom = dderom.to(device)

        print(
            "NDDE params",
            sum(p.numel() for p in dderom.parameters() if p.requires_grad),
        )

        trainer = LinearDDETrainer(
            dderom,
            lr_init=lr,
            lr_final=lr / 100,
            saving_path=default_dir,
            solver=RK4(),
        )

        dic_data = {
            "metadata": {
                "seed": args.seed,
                "input_shape": train_data.shape,
                "dataset_size": train_data.shape[0],
                "testset_size": val_data.shape[0],
                "batch_size ": train_loader.batch_size,
                "nb_delays": args.delays,
                "delays_init": list([l.item() for l in list_delays.cpu()]),
                "init_ts_length": init_ts_length,
                "validate_every": validate_every,
                "patience": args.patience,
                "lr_init": trainer.lr_init,
                "lr_final": trainer.lr_final,
                "max_epochs": max_epochs,
                "nb_parameters ": sum(p.numel() for p in dderom.parameters()),
                "dde_model_name": dderom.__class__.__name__,
                "dde_model_structure": str(dderom).split("\n"),
                "model_name": dderom.__class__.__name__,
                "optimizer_state_dict": trainer.optimizers.state_dict()
                                }
        }

        with open(default_dir + "/dde/hyper_parameters.json", "w") as file:
            json.dump([dic_data], file)
    
    if args.model == "ode" :
        dderom = ODELinearROMKol(
            A=A,
            hidden_channels=hidden_channels,
            activation=nn.SiLU,    
        )
        replace_all_batch_norm_modules_(dderom)

        dderom = dderom.to(device)

        print(
            "NDDE params",
            sum(p.numel() for p in dderom.parameters() if p.requires_grad),
        )

        trainer = LinearODETrainer(
            dderom,
            lr_init=lr,
            lr_final=lr / 100,
            saving_path=default_dir,
            solver=RK4(),
        )

        dic_data = {
            "metadata": {
                "seed": args.seed,
                "input_shape": train_data.shape,
                "dataset_size": train_data.shape[0],
                "testset_size": val_data.shape[0],
                "batch_size ": train_loader.batch_size,
                "init_ts_length": init_ts_length,
                "validate_every": validate_every,
                "patience": args.patience,
                "lr_init": trainer.lr_init,
                "lr_final": trainer.lr_final,
                "max_epochs": max_epochs,
                "nb_parameters ": sum(p.numel() for p in dderom.parameters()),
                "dde_model_name": dderom.__class__.__name__,
                "dde_model_structure": str(dderom).split("\n"),
                "model_name": dderom.__class__.__name__,
                "optimizer_state_dict": trainer.optimizers.state_dict()
                                }
        }

        with open(default_dir + "/ode/hyper_parameters.json", "w") as file:
            json.dump([dic_data], file)
    ##### plotting training data #####
    rdn_idx = np.random.randint(0, train_data.shape[0])
    prediction = []
    X0 = train_data[rdn_idx, 0].cpu().detach().numpy().flatten()
    for t in ts_train:
        new_X0 = dmd.predict(X0)
        prediction.append(new_X0.reshape(train_data[rdn_idx, 0].shape))
        X0 = new_X0
    prediction = np.stack(prediction, axis=0)

    plt.subplot(1, 3, 1)
    plt.imshow(prediction.real[0], label="Linear Rollout Prediction")
    plt.colorbar(orientation="horizontal")
    plt.subplot(1, 3, 2)
    plt.imshow(train_data[rdn_idx, 0].cpu().detach(), label="Truth")
    plt.colorbar(orientation="horizontal")
    plt.subplot(1, 3, 3)
    plt.imshow(
        np.abs(train_data[rdn_idx, 0].cpu().detach().numpy() - prediction.real[0]),
        label="diff",
    )
    plt.colorbar(orientation="horizontal")
    plt.savefig(default_dir + "/" + str(args.model) + "/training_data.png", bbox_inches="tight", dpi=100)
    plt.close()

    dderom.train()
    trainer.train(
        ts_train,
        ts_test,
        train_loader,
        test_loader,
        init_ts_length=init_ts_length,
        max_epochs=max_epochs,
        validate_every=validate_every,
        save_figure_every=1,
        patience=patience,
        discretize_then_optimize=False,
    )

    loss_func = nn.MSELoss()
    loss_test = []
    dderom.eval()
    for data in test_loader:
        ts_viz, ret, ys = trainer.evaluate(ts_test, data, ts_test.shape[0], False)
        loss_test.append(loss_func(ret, ys).cpu().detach().item())

    torch.save(
        torch.tensor(np.mean(loss_test)), default_dir +  "/" + str(args.model) + "/saved_data/test_loss.pt"
    )
    k = np.random.randint(0, ys.shape[0])
    j = torch.randint(high=ys.shape[1], size=())
    ts_eval, ret, ys = trainer.evaluate(
        ts_train,
        data,
        init_ts_length,
        True,
    )
    trainer.plot_training_prediction_example(
        ts_eval.cpu().detach().numpy(),
        ys[k, j].detach().cpu().numpy(),
        ret[k, j].detach().cpu().numpy(),
        trainer.saving_path + "/full_test_prediction_example.png",
        ndim_large=True,
    )
