import numpy as np
import time
import matplotlib.pyplot as plt

from kernel import build_kernel
from reward import build_reward
from value_iteration import value_iteration
from policy_iteration import policy_iteration


def compute_V(Q):
    return np.max(Q, axis=1)


def l1_diff(V1, V2):
    return np.sum(np.abs(V1 - V2))


if __name__ == "__main__":

    Ns = [4, 6, 8, 10, 12]

    l1_values = []
    vi_times = []
    pi_times = []

    for N in Ns:
        print(f"\nRunning for N = {N}")

        P = build_kernel(N)
        R = build_reward(N)

        t0 = time.time()
        Q_vi = value_iteration(P, R)
        t1 = time.time()

        vi_time = t1 - t0
        vi_times.append(vi_time)

        t0 = time.time()
        Q_pi = policy_iteration(N, P, R)
        t1 = time.time()

        pi_time = t1 - t0
        pi_times.append(pi_time)

        V_vi = compute_V(Q_vi)
        V_pi = compute_V(Q_pi)

        diff = l1_diff(V_vi, V_pi)
        l1_values.append(diff)

        print(f"L1 Difference: {diff}")
        print(f"VI Time: {vi_time:.4f}, PI Time: {pi_time:.4f}")

    plt.figure()
    plt.plot(Ns, l1_values, marker='o')
    plt.xlabel("N")
    plt.ylabel("L1 Difference")
    plt.title("L1 Difference between VI and PI")
    plt.grid()
    plt.show()

    plt.figure()
    plt.plot(Ns, vi_times, marker='o', label="Value Iteration")
    plt.plot(Ns, pi_times, marker='o', label="Policy Iteration")
    plt.xlabel("N")
    plt.ylabel("Time (seconds)")
    plt.title("Runtime Comparison")
    plt.legend()
    plt.grid()
    plt.show()