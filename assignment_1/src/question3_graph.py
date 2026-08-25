import numpy as np
import matplotlib.pyplot as plt
from estimate_kernel import estimate_kernel
from kernel import build_kernel
from reward import build_reward
from value_iteration import value_iteration


def compute_l1(Q1, Q2):
    return np.sum(np.abs(Q1 - Q2))

if __name__ == "__main__":
    N = 5
    Ks = [5, 10, 15, 20, 25]
    seeds = [0, 1, 2, 3, 4]

    P_exact = build_kernel(N)
    R = build_reward(N)
    Q_star = value_iteration(P_exact, R)

    mean_l1 = []
    std_l1 = []

    for K in Ks:
        print(f"\nK = {K}")
        l1_values = []

        for seed in seeds:
            np.random.seed(seed)

            P_hat = estimate_kernel(N, K)
            Q_hat = value_iteration(P_hat, R)

            diff = compute_l1(Q_hat, Q_star)
            l1_values.append(diff)

            print(f"Seed {seed}: {diff}")

        mean_val = np.mean(l1_values)
        std_val = np.std(l1_values)

        mean_l1.append(mean_val)
        std_l1.append(std_val)

        print(f"Mean: {mean_val}, Std: {std_val}")


plt.errorbar(Ks, mean_l1, yerr=std_l1, marker='o', capsize=5)
plt.xlabel("K")
plt.ylabel("L1 Difference")
plt.title("Mean ± Std of L1 Error vs K")
plt.grid()
plt.show()