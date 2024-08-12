import argparse
import json
import os
import warnings

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from models import DDE_DMDROM, ODE_DMDROM
from parametric_ks import to_tensor
from torchdde import  RK4
from trainer.dmd_dde_trainer import DMDDDETrainer
from trainer.dmd_ode_trainer import DMDODETrainer
from pydmd import DMD
import pickle


class MyDataset(Dataset):
    def __init__(self, ts, ys):
        self.ys = ys

    def __getitem__(self, index):
        return self.ys[index]

    def __len__(self):
        return self.ys.shape[0]


if __name__ == "__main__":
    matplotlib.use("Agg")
    warnings.filterwarnings("ignore")

    parser = argparse.ArgumentParser(description="Running node experiments")
    parser.add_argument("--seed", type=int, default=np.random.randint(0, 1000))
    parser.add_argument("--delays", type=int, required=True)
    parser.add_argument("--patience", type=int, required=True)
    parser.add_argument("--lr", type=float, required=True)
    parser.add_argument("--init_ts_length", type=int, required=True)
    parser.add_argument(
        "--model", default="all", choices=["dde", "ode", "lstm", "all", "anode"]
    )
    parser.add_argument("--data_saving_path", default="../data/", required=False)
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

    train_data = np.load(args.data_saving_path + args.dataset + "/train_data.npy")
    ts_train = np.load(args.data_saving_path + args.dataset + "/train_ts.npy")
    val_data = np.load(args.data_saving_path + args.dataset + "/val_data.npy")
    ts_val = np.load(args.data_saving_path + args.dataset + "/ts_val.npy")
    test_data = np.load(args.data_saving_path + args.dataset + "/test_data.npy")
    ts_test = np.load(args.data_saving_path + args.dataset + "/ts_test.npy")

   
    # Computing train DMD
    X = train_data[:, :-1].reshape(-1, 128).T  
    Y = train_data[:, 1:].reshape(-1, 128).T 
    dmd = DMD(svd_rank=40, forward_backward=True).fit(X, Y)
    
    print("finished generating data...")
    ts_train = to_tensor(ts_train).to(device)
    ts_val = to_tensor(ts_val).to(device)
    ts_test = to_tensor(ts_test).to(device)

    train_data = to_tensor(train_data).to(device)
    val_data = to_tensor(val_data).to(device)
    test_data = to_tensor(test_data).to(device)

    train_loader = DataLoader(train_data, batch_size=518, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=256, shuffle=False)
    test_loader = DataLoader(test_data, batch_size=256, shuffle=False)

    width, depth, activation = 86, 4, nn.ReLU
    assert args.init_ts_length < ts_train.shape[0]
    lr, init_ts_length, max_epochs, validate_every, patience = (
        args.lr,
        args.init_ts_length,
        100000,
        1,
        args.patience,
    )

    if args.model == "dde":

        print("TRAINNING DDE")
        nb_delay = args.delays
        min_delay, max_delay = (
            ts_train[2],
            ts_train[3],
        )

        list_delays = (min_delay - max_delay) * torch.rand(
            (nb_delay,), device=device
        ) + max_delay
        list_delays = list_delays.to(device)
        print("Init delays", list_delays)

        dt = ts_train[1] - ts_train[0]
        dderom = DDE_DMDROM(
            delays=list_delays,
            dmd=dmd,
            in_size=train_data.shape[-1],
            out_size=train_data.shape[-1],
            width_size=width,
            depth=depth,
            activation=activation,
            dt=dt
        )
       
        dderom = dderom.to(device)
        print(
            "NDDE params",
            sum(p.numel() for p in dderom.parameters() if p.requires_grad),
        )

        trainer = DMDDDETrainer(
            dderom,
            lr_init=lr,
            lr_final=lr,
            saving_path=default_dir,
            solver=RK4(),
        )
        pickle.dump(dmd, open(default_dir + "/dde/dmd.pkl", "wb"))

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
                "solver" : trainer.solver.__class__.__name__,
                "width": width,
                "depth": depth,
                "activation": activation.__name__,
                "optimizer_state_dict": trainer.optimizers.state_dict(),
    
            }
        }

        with open(default_dir + "/dde/hyper_parameters.json", "w") as file:
            json.dump([dic_data], file)

    if args.model == "ode":

        dt = ts_train[1] - ts_train[0]
        dt = dt
        dderom = ODE_DMDROM(
            dmd=dmd,
            in_size=train_data.shape[-1],
            out_size=train_data.shape[-1],
            width_size=width,
            depth=depth,
            activation=activation,
            dt=dt
        )
       
        dderom = dderom.to(device)
        print(
            "ODE DMDROM params",
            sum(p.numel() for p in dderom.parameters() if p.requires_grad),
        )

        trainer = DMDODETrainer(
            dderom,
            lr_init=lr,
            lr_final=lr,
            saving_path=default_dir,
            solver=RK4(),
        )
        pickle.dump(dmd, open(default_dir + "/ode/dmd.pkl", "wb"))

        dic_data = {
            "metadata": {
                "seed": args.seed,
                "input_shape": train_data.shape,
                "dataset_size": train_data.shape[0],
                "testset_size": val_data.shape[0],
                "batch_size ": train_loader.batch_size,
                "nb_delays": args.delays,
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
                "solver" : trainer.solver.__class__.__name__,
                "width": width,
                "depth": depth,
                "activation": activation.__name__,
                "optimizer_state_dict": trainer.optimizers.state_dict(),
    
            }
        }

        with open(default_dir + "/ode/hyper_parameters.json", "w") as file:
            json.dump([dic_data], file)


    ##### plotting training data #####
    rdn_idx = np.random.randint(0, train_data.shape[0])
    l = []
    X0 = train_data[rdn_idx, 0].cpu().detach().numpy()
    for t in ts_train : 
        new_X0 = dmd.predict(X0)
        l.append(new_X0)
        X0 = new_X0
    l = np.stack(l, axis=1)

    plt.subplot(1, 3, 1)
    plt.imshow(l.real.T, label="DMD Rollout Prediction")
    plt.colorbar(orientation="horizontal")
    plt.subplot(1, 3, 2)
    plt.imshow(train_data[rdn_idx].cpu().detach(), label="Truth")
    plt.colorbar(orientation="horizontal")
    plt.subplot(1, 3, 3)
    plt.imshow(np.abs(train_data[rdn_idx].cpu().detach().numpy() - l.real.T), label="diff")
    plt.colorbar(orientation="horizontal")
    plt.savefig(
        default_dir + "/" + str(args.model) + "/training_data.png", bbox_inches="tight", dpi=100
    )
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
        discretize_then_optimize=True if args.model == "ode" else False,
    )

    loss_func = nn.MSELoss()
    loss_test = []
    dderom.eval()
    for data in test_loader:
        ts_viz, ret, ys = trainer.evaluate(ts_test, data, ts_test.shape[0], False)
        loss_test.append(loss_func(ret, ys).cpu().detach().item())
    print("test loss", np.mean(loss_test))        
    torch.save(
        torch.tensor(np.mean(loss_test)), default_dir +"/" + str(args.model) + "/saved_data/test_loss.pt"
    )
    k = np.random.randint(0, ys.shape[0])
    ts_eval, ret, ys = trainer.evaluate(
                ts_train,
                data,
                ts_train.shape[0],
                True,
            )
    trainer.plot_training_prediction_example(
        ts_eval.cpu().detach().numpy(),
        ys[k].detach().cpu().numpy(),
        ret[k].detach().cpu().numpy(),
        trainer.saving_path + "/full_test_prediction_example.png",
    )
