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

from dde_closure_modelling.models.garlerkin_rom import QuadraticGalerkinROM
from dde_closure_modelling.models.models import DDEROM, ODEROM, to_tensor
from dde_closure_modelling.models.parametric_ks import ParametricKS
from dde_closure_modelling.models.pod_basis import PODBasis
from torchdde import RK4
from trainer.dde_trainer import DDETrainer
from trainer.ode_trainer import ODETrainer

if __name__ == "__main__":
    matplotlib.use("Agg")
    warnings.filterwarnings("ignore")

    parser = argparse.ArgumentParser(description="Running node experiments")
    parser.add_argument("--seed", type=int, default=np.random.randint(0, 1000))
    parser.add_argument("--delays", type=int, required=True)
    parser.add_argument("--n_modes", type=int, default=10, required=False)
    parser.add_argument("--patience", type=int, required=True)
    parser.add_argument("--lr", type=float, required=True)
    parser.add_argument("--init_ts_length", type=int, required=True)
    parser.add_argument("--model", default="dde", choices=["dde", "ode"])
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

    print("finished generating data...")

    n_modes = args.n_modes
    snapshots = train_data.reshape(-1, train_data.shape[-1]).T
    pod_basis = PODBasis(snapshots, n_modes)

    a_train_data = to_tensor(pod_basis.reduce(train_data))
    a_val_data = to_tensor(pod_basis.reduce(val_data))
    a_test_data = to_tensor(pod_basis.reduce(test_data))
    a_train_data = a_train_data.to(device)
    a_val_data = a_val_data.to(device)
    a_test_data = a_test_data.to(device)

    train_loader = DataLoader(a_train_data, batch_size=1024, shuffle=True)
    val_loader = DataLoader(a_val_data, batch_size=256, shuffle=False)
    test_loader = DataLoader(a_test_data, batch_size=256, shuffle=False)

    param_ks = ParametricKS()
    ks_rom = QuadraticGalerkinROM(pod_basis, param_ks)

    width, depth, activation = 128, 4, nn.SiLU
    assert args.init_ts_length < ts_train.shape[0]
    lr, init_ts_length, max_epochs, validate_every, patience = (
        args.lr,
        args.init_ts_length,
        1000000,
        1,
        args.patience,
    )

    if args.model == "dde":
        print("TRAINNING DDE")
        nb_delay = args.delays
        min_delay, max_delay = (
            ts_train[1],
            2 * ts_train[2],
        )

        list_delays = (min_delay - max_delay) * torch.rand(
            (nb_delay,), device=device
        ) + max_delay
        list_delays = list_delays.to(device)
        print("Init delays", list_delays)

        dderom = DDEROM(
            delays=list_delays,
            modes=pod_basis.modes,
            rom=ks_rom,
            in_size=n_modes,
            out_size=n_modes,
            width_size=width,
            depth=depth,
            activation=activation,
        )
        dderom = dderom.to(device)

        trainer = DDETrainer(
            pod_basis,
            dderom,
            lr_init=lr,
            lr_final=lr / 100,
            saving_path=default_dir,
            solver=RK4(),
        )

        pod_basis.save(default_dir + "/dde/saved_data/")

    elif args.model == "ode":
        dderom = ODEROM(
            modes=pod_basis.modes,
            rom=ks_rom,
            in_size=n_modes,
            out_size=n_modes,
            width_size=width,
            depth=depth,
            activation=activation,
        )
        dderom = dderom.to(device)
        print(
            "NDDE params",
            sum(p.numel() for p in dderom.parameters() if p.requires_grad),
        )

        trainer = ODETrainer(
            pod_basis,
            dderom,
            lr_init=lr,
            lr_final=lr / 100,
            saving_path=default_dir,
            solver=RK4(),
        )

        pod_basis.save(default_dir + "/ode/saved_data/")

    else:
        raise ValueError("Cant recognize model")

    dic_data = {
        "metadata": {
            "nb_modes": n_modes,
            "seed": args.seed,
            "input_shape": a_train_data.shape,
            "dataset_size": a_train_data.shape[0],
            "testset_size": a_val_data.shape[0],
            "batch_size ": train_loader.batch_size,
            "nb_delays": args.delays,
            "delays_init": (
                list([delay.item() for delay in list_delays.cpu()])
                if args.model == "dde"
                else None
            ),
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
            "width": width,
            "depth": depth,
            "activation": activation.__name__,
            "optimizer_state_dict": trainer.optimizers.state_dict(),
            "parametric_model": param_ks.__class__.__name__,
            "galerkin_rom": ks_rom.__class__.__name__,
        }
    }

    with open(
        default_dir + "/" + str(args.model) + "/hyper_parameters.json", "w"
    ) as file:
        json.dump([dic_data], file)

    ##### plotting training data #####
    rdn_idx = np.random.randint(0, train_data.shape[0])
    reconstruction = pod_basis.reconstruct_one_traj(
        pod_basis.reduce_one_traj(train_data[rdn_idx])
    )
    plt.subplot(1, 3, 1)
    plt.imshow(reconstruction, label="reconstruction")
    plt.colorbar(orientation="horizontal")
    plt.subplot(1, 3, 2)
    plt.imshow(train_data[rdn_idx], label="Truth")
    plt.colorbar(orientation="horizontal")
    plt.subplot(1, 3, 3)
    plt.imshow(np.abs(train_data[rdn_idx] - reconstruction), label="diff")
    plt.colorbar(orientation="horizontal")
    plt.savefig(
        default_dir + "/" + str(args.model) + "/training_data.png",
        bbox_inches="tight",
        dpi=100,
    )
    plt.close()

    dderom.eval()
    ret = trainer.solver.integrate(
        trainer.model.call_rom, ts_train, a_train_data[:, 0], None
    )
    trainer.plot_training_prediction_example_modes(
        ts_train,
        a_train_data[rdn_idx],
        ret[rdn_idx],
        trainer.saving_path + "/uncorrected_rom_modes_prediction_example.png",
    )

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
        discretize_then_optimize=True,
    )

    loss_func = nn.MSELoss()
    loss_test = []
    dderom.eval()
    for data in test_loader:
        ts_viz, ret, ys = trainer.evaluate(ts_test, data, ts_test.shape[0], False)
        loss_test.append(loss_func(ret, ys).cpu().detach().item())
    print("test loss", np.mean(loss_test))
    torch.save(
        torch.tensor(np.mean(loss_test)),
        default_dir + "/" + str(args.model) + "/saved_data/test_loss.pt",
    )
    k = np.random.randint(0, ys.shape[0])
    trainer.plot_training_prediction_example(
        ts_viz.cpu().detach().numpy(),
        trainer.V.reconstruct_one_traj(ys[k].detach().cpu().numpy()),
        trainer.V.reconstruct_one_traj(ret[k].detach().cpu().numpy()),
        trainer.saving_path + "/full_test_prediction_example.png",
    )
    trainer.plot_training_prediction_example_modes(
        ts_viz,
        ys[k],
        ret[k],
        trainer.saving_path + "/full_test_modes_prediction_example.png",
    )
