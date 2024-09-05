import abc

import matplotlib.pyplot as plt
import torch


class BaseTrainer(abc.ABC):
    def __init__(self, model, lr_init, lr_final, saving_path):
        self.model = model
        self.lr_init = lr_init
        self.lr_final = lr_final
        self.saving_path = saving_path

    @abc.abstractmethod
    def train(self):
        pass

    @abc.abstractmethod
    def evaluate(self):
        pass

    @abc.abstractmethod
    def validate(self):
        pass

    @staticmethod
    def plot_training_prediction_example(y_truth, y_pred, saving_path):
        if len(y_truth.shape) <= 2:
            plt.plot(y_truth.cpu().detach().numpy(), label="Truth")
            plt.plot(y_pred.cpu().detach().numpy(), "--", label="Pred")
            plt.legend()
            plt.savefig(saving_path, bbox_inches="tight", dpi=100)
            plt.close()
        else:
            idx = torch.randint(low=1, high=y_truth.shape[0], size=())
            plt.subplot(321)
            plt.title("Truth")
            plt.imshow(
                y_truth[idx].cpu().detach().numpy(),
                vmin=torch.min(y_truth[idx]).item(),
                vmax=torch.max(y_truth[idx]).item(),
            )
            plt.colorbar()
            plt.subplot(322)
            plt.title("Pred")
            plt.imshow(
                y_pred[idx].cpu().detach().numpy(),
                vmin=torch.min(y_truth[idx]).item(),
                vmax=torch.max(y_truth[idx]).item(),
            )
            plt.colorbar()
            plt.subplot(323)
            plt.title("Mean Error")
            error = torch.abs(y_truth[idx] - y_pred[idx])
            plt.imshow(
                error.cpu().detach().numpy(),
                vmin=0.0,
                vmax=torch.max(error).item(),
            )
            plt.colorbar()
            plt.savefig(saving_path, bbox_inches="tight", dpi=100)
            plt.close()

    @staticmethod
    def plot_loss(losses, eval_losses, length_traj, saving_path):
        plt.plot(range(len(losses)), losses, label="Train")
        plt.plot(range(len(eval_losses)), eval_losses, "--", label="Validation")
        plt.legend()
        plt.yscale("log")
        plt.ylabel("Loss")
        plt.xlabel("Training iterations")
        ax = plt.gca().twinx()
        ax.plot(length_traj, "r")
        ax.set_ylabel("Trajectory Length", rotation=90, labelpad=15)

        plt.savefig(saving_path, bbox_inches="tight", dpi=100)
        plt.close()
