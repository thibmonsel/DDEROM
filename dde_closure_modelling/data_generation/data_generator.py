import argparse
import json
import os
import numpy as np
import torch
from dde_closure_modelling.models.parametric_ks import ParametricKS
import sys
import seaborn as sns
import matplotlib.pyplot as plt


def compare_statistics(data_gt, data_pred, label, datapred2=None, datapred3=None):
    nb_modes = data_gt.shape[-1]
    if nb_modes > 10:
        row, col = nb_modes // 5, 5
    else:
        row, col = nb_modes // 2, 2
    for i in range(nb_modes):
        plt.subplot(row, col, i + 1)

        sns.kdeplot(
            data=data_gt[..., i].flatten(),
            ax=plt.gca(),
            linewidth=8.0,
            label=label[0],
        )
        sns.kdeplot(
            data=data_pred[..., i].flatten(),
            ax=plt.gca(),
            linestyle="--",
            label=label[1],
            linewidth=8.0,
            color="#2ca02c",
        )
        if datapred2 is not None:
            sns.kdeplot(
                data=datapred2[..., i].flatten(),
                linestyle="--",
                ax=plt.gca(),
                label=label[2],
                linewidth=8.0,
                color="#ff7f0e",
            )
        if datapred3 is not None:
            sns.kdeplot(
                data=datapred3[..., i].flatten(),
                linestyle="--",
                ax=plt.gca(),
                label=label[3],
                linewidth=8.0,
                color="#FF0000",
            )
        plt.title(r"$\alpha_{:}$".format(i))
    plt.legend()
    
def check_split_indices(ys, saving_path, nb_split_indices):
    for i in range(1, nb_split_indices + 1):
        if not os.path.exists(saving_path + f"/train_indices_{i}.pt"):
            train_len = int(ys.shape[0] * 0.8)
            val_len = int(ys.shape[0] * 0.9)
            indices = np.arange(ys.shape[0])
            np.random.shuffle(indices)
            train_indices, val_len_indices, test_indices = (
                indices[:train_len],
                indices[train_len:val_len],
                indices[val_len:],
            )
            torch.save(train_indices, saving_path + f"/train_indices_{i}.pt")
            torch.save(test_indices, saving_path + f"/test_indices_{i}.pt")
            torch.save(val_len_indices, saving_path + f"/val_indices_{i}.pt")
        else:
            print(f"Already exist file : saving_path" + f"/train_indices_{i}.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generating dataset")
    parser.add_argument("--seed", type=int, default=np.random.randint(0, 1000))
    parser.add_argument(
        "--dataset",
        choices=[
            "ks_rom",
            "kolmogorov",
        ],
    )
    parser.add_argument("--dataset_saving_path", default="../data/")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    saving_path = args.dataset_saving_path + "/" + args.dataset
    os.makedirs(saving_path, exist_ok=True)
    if args.dataset == "ks_rom":
        if any(file.endswith("train_data.npy") for file in os.listdir(saving_path)):
            pass
        else:
            np.random.seed(args.seed)
            torch.cuda.manual_seed(args.seed)
            torch.manual_seed(args.seed)
            torch.set_default_dtype(torch.float32)

            #### GENERATING DATA #####
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

            ts_train = torch.linspace(0, 60, 600)
            ts_val = torch.linspace(0, 60, 600)
            ts_test = torch.linspace(0, 90, 900)
            ts_train = ts_train.to(device)
            ts_test = ts_test.to(device)
            ts_val = ts_val.to(device)
            dt = ts_train[1] - ts_train[0]
            dt = dt.to(device)

            trainset_size, valtest_size, testset_size = 2048, 128, 100
            param_ks = ParametricKS()
            train_data = param_ks.generate_trajectories(
                trainset_size, ts_train.cpu().numpy()
            )
            val_data = param_ks.generate_trajectories(
                valtest_size, ts_val.cpu().numpy()
            )
            test_data = param_ks.generate_trajectories(
                testset_size, ts_test.cpu().numpy()
            )

            train_data = train_data[:, 300:600]
            val_data = val_data[:, 300:600]
            test_data = test_data[:, 300:600]
            ts_train = ts_train[:300].cpu().numpy()
            ts_val = ts_val[:300].cpu().numpy()
            ts_test = ts_test[:300].cpu().numpy()

            dic_data = {
                "seed": args.seed,
                "input_shape": train_data.shape[0],
                "trainset_size": trainset_size,
                "valtest_size": valtest_size,
                "testset_size": testset_size,
                "ts_train_t0": float(ts_train[0]),
                "ts_train_t1": float(ts_train[-1]),
                "ts_train_shape": ts_train.shape,
                "ts_val_t0": float(ts_val[0]),
                "ts_val_t1": float(ts_val[-1]),
                "ts_val_shape": ts_val.shape,
                "ts_test_t0": float(ts_test[0]),
                "ts_test_t1": float(ts_test[-1]),
                "ts_test_shape": ts_test.shape,
            }

            np.save(saving_path + "/train_data.npy", train_data)
            np.save(saving_path + "/train_ts.npy", ts_train)
            np.save(saving_path + "/val_data.npy", val_data)
            np.save(saving_path + "/ts_val.npy", ts_val)
            np.save(saving_path + "/test_data.npy", test_data)
            np.save(saving_path + "/ts_test.npy", ts_test)

            with open(
                saving_path + "/data_generation_hyper_parameters.json", "w"
            ) as file:
                json.dump([dic_data], file)

    if args.dataset == "kolmogorov":
        try:
            from dde_closure_modelling.data_generation.data_kol_generator import (
                generate_kol_data,
            )
        except:
            print(
                "Error importing the function generate_kol_data from generate_kol_flow.py"
            )
            sys.exit(1)

        generate_kol_data(saving_path, size=32)
