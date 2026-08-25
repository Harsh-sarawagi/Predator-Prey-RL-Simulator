import torch
import random
import numpy as np
from pathlib import Path

from policy_network import PolicyNetwork
from simple_sga import simple_SGA
from adam_train import train_adam
from plots_utils import plot_curve

if __name__ == "__main__":
    torch.manual_seed(0)
    random.seed(0)
    np.random.seed(0)

    # print("Training with SGD...\n")
    # policy1 = PolicyNetwork()
    # rewards_sgd = simple_SGA(policy1, iterations=400, lr=0.005)
    # plot_curve(rewards_sgd, "SGD Learning Curve")

    print("\nTraining with Adam...\n")
    policy2 = PolicyNetwork()
    rewards_adam = train_adam(policy2, iterations=500, lr=0.001)
    project_root = Path(__file__).resolve().parent.parent
    plot_curve(rewards_adam, "Adam Learning Curve", project_root / "outputs")