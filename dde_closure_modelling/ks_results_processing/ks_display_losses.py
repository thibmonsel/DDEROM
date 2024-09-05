import os
import sys

# dirty way of doing it should do __init__ instead
sys.path.insert(1, os.getcwd() + "/../")

from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import torch


#### PLOTTING FOR POD GARLERKIN ####
data_path = "/home/monsel/Desktop/trained_rom_models/ks/pod_galerkin/"
color = ["r", "b", "g", "r", "c", "m", "y", "k"]

device = "cpu"
dir_to_add = "../"
nb_modes = 4
directory = [
    dir_to_add + f"{nb_modes}_modes_1_delay",
    dir_to_add + f"{nb_modes}_modes_2_delay",
    dir_to_add + f"{nb_modes}_modes_3_delay",
]

print("plotting losses for all delays")
for sub_path in directory:
    sub_fold = os.listdir(data_path + sub_path + "/dde_rom")
    for i, sub in enumerate(sub_fold):
        data = torch.load(
            data_path
            + sub_path
            + "/dde_rom/"
            + sub
            + "/dde/saved_data/last_training_loss.pt"
        )
        data2 = torch.load(
            data_path
            + sub_path
            + "/dde_rom/"
            + sub
            + "/dde/saved_data/last_eval_loss.pt"
        )
        plt.plot(data, c=color[0])
        plt.plot(data2, "-.", c=color[1])


legend_elements = [
    Line2D([0], [0], color=color[0], lw=1, label="Train"),
    Line2D([0], [0], color=color[1], lw=1, linestyle="-.", label="Validation"),
]

plt.legend(handles=legend_elements)
plt.yscale("log")
plt.show()
plt.close()

#### PLOTTING LOSS COMPARISON BETWEEN CDROM AND DDEROM for a given # of modes ####

fig = plt.figure()
ax1 = fig.add_subplot(1, 2, 1)
ax2 = fig.add_subplot(1, 2, 2, sharey=ax1)

print("plotting comparison between dde closure and cdrom closure")

ax1.set_title(f"cdrom losses (nb_modes = {nb_modes})")
for sub_path in [directory[0]]:
    sub_fold = os.listdir(data_path + "/" + sub_path + "/cdrom")
    for sub in sub_fold:
        data = torch.load(
            data_path + sub_path + "/cdrom/" + sub + "/last_model.trch",
            map_location=torch.device("cpu"),
        )
        if torch.any(torch.tensor(data["losses"]) > 10):
            pass
        else:
            ax1.plot(data["losses"], label="cdrom", c=color[0])
            ax1.plot(data["val_losses"], ":", label="eval_cdrom", c=color[1])
ax1.set_yscale("log")
legend_elements = [
    Line2D([0], [0], color=color[0], lw=1, label="Train"),
    Line2D([0], [0], color=color[1], lw=1, linestyle=":", label="Validation"),
]
ax1.legend(handles=legend_elements)

ax1.set_ylabel("Loss")
ax1.set_xlabel("Steps")

ax2.set_title(f"dderom Losses (nb_modes = {nb_modes})")
for sub_path in directory:
    sub_fold = os.listdir(data_path + sub_path + "/dde_rom")
    for sub in sub_fold:
        data = torch.load(
            data_path
            + sub_path
            + "/dde_rom/"
            + sub
            + "/dde/saved_data/last_training_loss.pt"
        )
        data2 = torch.load(
            data_path
            + sub_path
            + "/dde_rom/"
            + sub
            + "/dde/saved_data/last_eval_loss.pt"
        )
        ax2.plot(data, label="dde", c=color[0])
        ax2.plot(data2, ":", label="eval_dde", c=color[1])
ax2.set_yscale("log")
ax2.set_xlabel("Steps")
legend_elements = [
    Line2D([0], [0], color=color[0], lw=1, label="Train"),
    Line2D([0], [0], color=color[1], lw=1, linestyle=":", label="Validation"),
]
ax2.legend(handles=legend_elements)
plt.show()

#### PLOTTING FOR DMD ######

data_path = "/home/monsel/Desktop/trained_rom_models/ks/dmd/" + dir_to_add
color = ["r", "b", "g", "r", "c", "m", "y", "k"]

directory = ["1_delay", "2_delay", "3_delay"]

for sub_path in directory:
    sub_fold = os.listdir(data_path + sub_path + "/dmd_rom")
    for i, sub in enumerate(sub_fold):
        data = torch.load(
            data_path
            + sub_path
            + "/dmd_rom/"
            + sub
            + "/dde/saved_data/last_training_loss.pt"
        )
        data2 = torch.load(
            data_path
            + sub_path
            + "/dmd_rom/"
            + sub
            + "/dde/saved_data/last_eval_loss.pt"
        )
        plt.plot(data, c=color[0])
        plt.plot(data2, "-.", c=color[1])

print("DMD DDE ROM losses for all delays")
legend_elements = [
    Line2D([0], [0], color=color[0], lw=1, label="Train"),
    Line2D([0], [0], color=color[1], lw=1, linestyle="-.", label="Validation"),
]

plt.legend(handles=legend_elements)
plt.yscale("log")
plt.show()
plt.close()

#### PLOTTING LOSS COMPARISON BETWEEN CDROM AND DDEROM for DMD rom ####

fig = plt.figure()
ax1 = fig.add_subplot(1, 2, 1)
ax2 = fig.add_subplot(1, 2, 2, sharey=ax1)

ax1.set_title(f"cdrom DMD losses")
for sub_path in ["cdrom"]:
    sub_fold = os.listdir(data_path + sub_path)
    for sub in sub_fold:
        data = torch.load(
            data_path + sub_path + "/" + sub + "/last_model.trch",
            map_location=torch.device("cpu"),
        )
        if torch.any(torch.tensor(data["losses"]) > 10):
            pass
        else:
            ax1.plot(data["losses"], label="cdrom", c=color[0])
            ax1.plot(data["val_losses"], ":", label="eval_cdrom", c=color[1])
ax1.set_yscale("log")
legend_elements = [
    Line2D([0], [0], color=color[0], lw=1, label="Train"),
    Line2D([0], [0], color=color[1], lw=1, linestyle=":", label="Validation"),
]
ax1.legend(handles=legend_elements)

ax1.set_ylabel("Loss")
ax1.set_xlabel("Steps")

ax2.set_title(f"dderom DMD Losses")
for sub_path in directory:
    sub_fold = os.listdir(data_path + sub_path + "/dmd_rom")
    for sub in sub_fold:
        data = torch.load(
            data_path
            + sub_path
            + "/dmd_rom/"
            + sub
            + "/dde/saved_data/last_training_loss.pt"
        )
        data2 = torch.load(
            data_path
            + sub_path
            + "/dmd_rom/"
            + sub
            + "/dde/saved_data/last_eval_loss.pt"
        )
        ax2.plot(data, label="dde", c=color[0])
        ax2.plot(data2, ":", label="eval_dde", c=color[1])
ax2.set_yscale("log")
ax2.set_xlabel("Steps")
legend_elements = [
    Line2D([0], [0], color=color[0], lw=1, label="Train"),
    Line2D([0], [0], color=color[1], lw=1, linestyle=":", label="Validation"),
]
ax2.legend(handles=legend_elements)
plt.show()
