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

from torchdde import DDESolver, Euler, TorchLinearInterpolator, ddesolve_adjoint
from trainer.base_trainer import BaseTrainer


class DMDDDETrainer(BaseTrainer):
    def __init__(
        self, model, lr_init, lr_final, saving_path, solver=Euler(), create_dir=True
    ):
        super().__init__(model, lr_init, lr_final, saving_path)
        self.saving_path = saving_path + "/dde"
        delay_params = list(
            filter(lambda kv: kv[0] in ["delays"], self.model.named_parameters())
        )
        nn_params = list(
            filter(lambda kv: kv[0] not in ["delays"], self.model.named_parameters())
        )
        self.optimizers = torch.optim.Adam(
            [
                {
                    "params": [temp[1] for temp in nn_params],
                },
                {
                    "params": [temp[1] for temp in delay_params],
                    "lr": lr_init,
                    "weight_decay": 0.0,
                },
            ],
            lr=lr_init,
            weight_decay=1e-5,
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

        if discretize_then_optimize:
            print(
                "Your are using discretize then optimize therefore you cannot learn delays"
            )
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
                if freeze_vf_weights:
                    for i, param in enumerate(self.model.parameters()):
                        if i > 1:
                            param.requires_grad = False
                if freeze_delay_weights:
                    for i, param in enumerate(self.model.parameters()):
                        if i == 0:
                            param.requires_grad = False
                            break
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
                try:
                    self.clamp_delays(ts_train)
                except:
                    pass

                if epoch % save_figure_every == 0 or epoch == max_epochs - 1:
                    print(
                        "Epoch : {}, Step {}/{}, Length {}, Loss : {:.3e}, Tau {}, Time {}, lr {}".format(
                            epoch,
                            p,
                            len(train_loader),
                            init_ts_length,
                            loss.item(),
                            [d.item() for d in self.model.delays],
                            time.time() - t,
                            self.optimizers.param_groups[0]["lr"],
                        )
                    )
                tmp_loss.append(loss.item())
                delay_values.append(self.model.delays.clone().detach())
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
                    delay_saving_path = self.saving_path + f"/delays_evolution/"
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
                    self.plot_delay_evolution(delay_values, delay_saving_path)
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
                        delay_values,
                        self.saving_path + "/saved_data/last_delay_values.pt",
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
                    # g["lr"] -= (1 - lr_multiplier) * g["lr"]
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
                        delay_values,
                        self.saving_path + "/saved_data/last_delay_values.pt",
                    )
                    torch.save(
                        lr_evol,
                        self.saving_path + "/saved_data/lr_evol.pt",
                    )
                    return

            losses.append(mean(tmp_loss))
            length_traj.append(init_ts_length)

    def clamp_delays(self, ts):
        exceeded_delays = self.model.delays.clone().detach() >= ts[-1]
        if torch.any(exceeded_delays):
            self.model.delays = torch.nn.Parameter(
                torch.where(
                    exceeded_delays,
                    ts[-2],
                    self.model.delays,
                )
            )
            print(
                "Gradient descent wants to increase the delay to the value ts[-1] which is impossible, exiting training"
            )
            warnings.warn(
                "Gradient descent wants to increase the delay to the value ts[-1] which is impossible, exiting training"
            )
            exit()

        exceeded_delays2 = self.model.delays.clone().detach() < ts[1] - ts[0]
        if torch.any(exceeded_delays2):
            self.model.delays = torch.nn.Parameter(
                torch.where(
                    exceeded_delays2,
                    ts[1] - ts[0],
                    self.model.delays,
                )
            )
            print(
                "Gradient descent wants to descrease the delay to its min limit ie dt, we set it to dt"
            )
            warnings.warn(
                "Gradient descent wants to descrease the delay to its min limit ie dt, we set it to dt"
            )
            exit()

    def evaluate(self, ts, data, init_ts_length, discretize_then_optimize):
        if discretize_then_optimize:
            dde_solver = DDESolver(self.solver, self.model.delays)

        bool_ar = ts > (max(self.model.delays) + (ts[1] - ts[0]))
        idx = bool_ar.nonzero()[0] + 1
        ts_history_train, ts_train = (
            ts[:idx],
            ts[idx - 1 : idx + init_ts_length],
        )
        ys_history, ys = (
            data[:, :idx],
            data[:, idx - 1 : idx + init_ts_length],
        )
        history_interpolator = TorchLinearInterpolator(ts_history_train, ys_history)
        history_function = lambda t: history_interpolator(t)

        if discretize_then_optimize:
            self.model.delays.requires_grad = False
            ret, _ = dde_solver.integrate(self.model, ts_train, history_function, None)
        else:
            ret = ddesolve_adjoint(
                history_function, self.model, ts_train, None, self.solver
            )
        return ts_train, ret, ys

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
    def plot_delay_evolution(delays, saving_path):
        tmp_delays = torch.stack(delays)
        for i in range(tmp_delays.shape[1]):
            plt.plot(
                range(tmp_delays.shape[0]),
                tmp_delays[:, i].cpu().detach().numpy(),
            )
            plt.xlabel("Training iterations")
            plt.ylabel(f"Delay #{i} ")
            plt.savefig(saving_path + f"delays_{i}.png", bbox_inches="tight", dpi=100)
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
