import os
import time
import warnings
from statistics import mean

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
from matplotlib import colors

from torchdde import DDESolver, Euler, TorchLinearInterpolator, odesolve_adjoint
from trainer.base_trainer import BaseTrainer


class DMDODETrainer(BaseTrainer):
    def __init__(
        self, model, lr_init, lr_final, saving_path, solver=Euler(), create_dir=True
    ):
        super().__init__(model, lr_init, lr_final, saving_path)
        self.saving_path = saving_path + "/ode"
        self.optimizers = torch.optim.Adam(
            self.model.parameters(), lr=lr_init, weight_decay=1e-5
        )
        self.solver = solver
        if create_dir:
            self.create_directories()

    def create_directories(self):
        os.makedirs(self.saving_path, exist_ok=True)
        os.makedirs(self.saving_path + "/training")
        os.makedirs(self.saving_path + "/delays_evolution")
        os.makedirs(self.saving_path + "/saved_data")

    def train(
        self,
        ts_train,
        ts_test,
        train_loader,
        val_loader,
        init_ts_length=5,
        loss_func=nn.MSELoss(),
        max_epochs=5000,
        patience=10,
        validate_every=1,
        save_figure_every=50,
        freeze_vf_weights=False,
        freeze_delay_weights=False,
        discretize_then_optimize=False,
    ):

        losses, eval_losses, delay_values, length_traj, lr_evol = (
            [],
            torch.Tensor(),
            [],
            [],
            [],
        )
        best_val_counter = 0
        best_val_loss = torch.inf
        for epoch in range(1, max_epochs + 1):
            self.model.train()
            tmp_loss = []
            for p, data in enumerate(train_loader):
                self.optimizers.zero_grad()
                t = time.time()
                ts_eval, ret, ys = self.evaluate(
                    ts_train,
                    data,
                    init_ts_length,
                    discretize_then_optimize,
                )
                loss = loss_func(ret, ys)
                loss.backward()
                self.optimizers.step()
                if epoch % save_figure_every == 0 or epoch == max_epochs - 1:
                    print(
                        "Epoch : {}, Step {}/{}, Length {}, Loss : {:.3e}, Time {}, lr {}".format(
                            epoch,
                            p,
                            len(train_loader),
                            init_ts_length,
                            loss.item(),
                            time.time() - t,
                            self.optimizers.param_groups[0]["lr"],
                        )
                    )
                tmp_loss.append(loss.item())
                lr_evol.append(
                    self.optimizers.param_groups[-1]["lr"].item()
                    if type(self.optimizers.param_groups[-1]["lr"]) == torch.Tensor
                    else self.optimizers.param_groups[-1]["lr"]
                )
                ### Visualization ###
                if epoch % save_figure_every == 0 or epoch == max_epochs - 1:
                    k = np.random.randint(0, data.shape[0])

                    training_prediction_example_path = (
                        self.saving_path + f"/training/epoch_{epoch}.png"
                    )
                    loss_path = self.saving_path + "/loss.png"
                    lr_saving_path = self.saving_path + "/evol_lr.png"

                    if ys.ndim > 3:
                        j = torch.randint(high=ys.shape[1], low=1, size=())
                        self.plot_training_prediction_example(
                            ts_eval.cpu().detach().numpy(),
                            ys[k, j].detach().cpu().numpy(),
                            ret[k, j].detach().cpu().numpy(),
                            training_prediction_example_path,
                            ndim_large=True,
                        )
                    else:
                        self.plot_training_prediction_example(
                            ts_eval.cpu().detach().numpy(),
                            ys[k].detach().cpu().numpy(),
                            ret[k].detach().cpu().numpy(),
                            training_prediction_example_path,
                        )
                    self.plot_loss(losses, eval_losses, length_traj, loss_path)
                    self.plot_lr_evol(lr_evol, lr_saving_path)

                    torch.save(
                        length_traj,
                        self.saving_path + "/saved_data/last_length_traj.pt",
                    )
                    torch.save(
                        losses,
                        self.saving_path + "/saved_data/last_training_loss.pt",
                    )
                    torch.save(
                        eval_losses,
                        self.saving_path + "/saved_data/last_eval_loss.pt",
                    )
                    torch.save(
                        self.model.state_dict(),
                        self.saving_path + "/saved_data/last_model.pt",
                    )
                    torch.save(
                        lr_evol,
                        self.saving_path + "/saved_data/lr_evol.pt",
                    )

            if epoch % validate_every == 0:
                tmp_eval_loss = self.validate(
                    ts_test,
                    val_loader,
                    init_ts_length,
                    discretize_then_optimize,
                    epoch % save_figure_every == 0,
                    loss_func,
                )
                mean_tmp_eval_loss = torch.mean(tmp_eval_loss)
                eval_losses = torch.cat([eval_losses, mean_tmp_eval_loss.unsqueeze(0)])
                if mean_tmp_eval_loss.item() < best_val_loss:
                    best_val_loss = mean_tmp_eval_loss
                    best_val_counter = 0
                    torch.save(
                        self.model.state_dict(),
                        self.saving_path + "/saved_data/best_model.pt",
                    )
                else:
                    best_val_counter += 1

            if best_val_counter > patience:
                init_ts_length += 1
                best_val_counter = 0
                best_val_loss = torch.inf
                for g in self.optimizers.param_groups:
                    g["lr"] = 0.98 * g["lr"]

                torch.save(
                    losses,
                    self.saving_path + "/saved_data/last_training_loss.pt",
                )
                torch.save(
                    self.model.state_dict(),
                    self.saving_path + "/saved_data/last_model.pt",
                )
                torch.save(
                    delay_values,
                    self.saving_path + "/saved_data/last_delay_values.pt",
                )

                idx = (ts_train >= max(self.model.delays)).nonzero().flatten()[0]
                if idx + init_ts_length >= ts_train.shape[0] + 1:
                    print("Finished training, exiting")
                    torch.save(
                        losses,
                        self.saving_path + "/saved_data/last_training_loss.pt",
                    )
                    torch.save(
                        eval_losses,
                        self.saving_path + "/saved_data/last_eval_loss.pt",
                    )
                    torch.save(
                        self.model.state_dict(),
                        self.saving_path + "/saved_data/last_model.pt",
                    )
                    torch.save(
                        lr_evol,
                        self.saving_path + "/saved_data/lr_evol.pt",
                    )
                    return

            losses.append(mean(tmp_loss))
            length_traj.append(init_ts_length)

    def evaluate(self, ts, data, init_ts_length, discretize_then_optimize):
        ts_train = ts[:init_ts_length]
        ys_train = data[:, :init_ts_length]
        if discretize_then_optimize:
            ret = self.solver.integrate(self.model, ts_train, ys_train[:, 0], None)
        else:
            ret = odesolve_adjoint(
                ys_train[:, 0], self.model, ts_train, None, self.solver
            )
        return ts_train, ret, ys_train

    def validate(
        self,
        ts_val,
        val_loader,
        init_ts_length,
        discretize_then_optimize,
        plot_last_test_batch,
        loss_func=nn.MSELoss(),
    ):
        eval_losses = []
        self.model.eval()
        for i, eval_data in enumerate(val_loader):
            ts_eval, ret, ys = self.evaluate(
                ts_val, eval_data, init_ts_length, discretize_then_optimize
            )

            loss = loss_func(ret, ys)
            eval_losses.append(loss.item())
            if plot_last_test_batch:
                k = torch.randint(high=ys.shape[0], size=())
                saving_path = self.saving_path + f"/last_test_pred_batch{i}.png"
                if ys.ndim > 3:
                    j = torch.randint(high=ys.shape[1], low=1, size=())
                    self.plot_training_prediction_example(
                        ts_eval.cpu().detach().numpy(),
                        ys[k, j].detach().cpu().numpy(),
                        ret[k, j].detach().cpu().numpy(),
                        saving_path,
                        ndim_large=True,
                    )
                else:
                    self.plot_training_prediction_example(
                        ts_eval.cpu().detach().numpy(),
                        ys[k].detach().cpu().numpy(),
                        ret[k].detach().cpu().numpy(),
                        saving_path,
                    )

        return torch.tensor(eval_losses)

    def compare_statistics(self, data_gt, data_pred, saving_path):
        sns.kdeplot(
            data=data_gt.cpu().detach().numpy().flatten(),
            ax=plt.gca(),
            label="Truth",
            linewidth=5.0,
        )
        sns.kdeplot(
            data=data_pred.cpu().detach().numpy().flatten(),
            ax=plt.gca(),
            label="Prediction",
            linewidth=5.0,
        )
        plt.savefig(saving_path)
        plt.close()

    @staticmethod
    def plot_lr_evol(lr_evol, saving_path):
        plt.plot(
            lr_evol,
        )
        plt.xlabel("Training iterations")
        plt.ylabel("lr")
        plt.savefig(saving_path, bbox_inches="tight", dpi=100)
        plt.close()

    @staticmethod
    def plot_training_prediction_example(
        ts, y_truth, y_pred, saving_path, normalize=False, ndim_large=False
    ):
        extend_range = [0, 22, ts[-1], ts[0]] if not ndim_large else None
        diff = np.abs(y_truth - y_pred)
        mini = min(np.min(y_truth), np.min(y_pred))
        maxi = max(np.max(y_truth), np.max(y_pred))
        fig, (ax0, ax1, ax2) = plt.subplots(1, 3)
        im0 = ax0.imshow(
            y_pred.T, extent=extend_range, vmin=mini, vmax=maxi, label="reconstruction"
        )
        plt.colorbar(im0, ax=ax0, location="bottom")
        ax0.set_xlabel("x")
        ax0.set_ylabel("t")
        im1 = ax1.imshow(
            y_truth.T, extent=extend_range, vmin=mini, vmax=maxi, label="Truth"
        )
        plt.colorbar(im1, ax=ax1, location="bottom")
        ax1.set_xlabel("x")
        if normalize:
            im2 = ax2.imshow(
                diff.T,
                extent=extend_range,
                vmin=mini,
                vmax=maxi,
                label="diff",
                # norm=colors.Normalize(vmin=10e-5, vmax=np.max(diff)),
            )
        else:
            im2 = ax2.imshow(
                diff.T,
                extent=extend_range,
                vmin=0,
                vmax=maxi,
                label="diff",
                # norm=colors.Normalize(vmin=10e-5, vmax=np.max(diff)),
            )
        ax2.set_xlabel("x")
        plt.colorbar(im2, ax=ax2, location="bottom")
        plt.savefig(saving_path, bbox_inches="tight", dpi=100)
        plt.close()
