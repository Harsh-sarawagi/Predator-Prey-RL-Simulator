import numpy as np
from estimate_kernel import estimate_kernel
from kernel import build_kernel
from reward import build_reward
from value_iteration import value_iteration

def compute_l1(Q1, Q2):
    return np.sum(np.abs(Q1 - Q2))


if __name__ == "__main__":
    N = 5
    Ks = [5, 10, 15, 20, 25]

    P_exact = build_kernel(N)
    R = build_reward(N)

    print("Computing exact Q*...")
    Q_star = value_iteration(P_exact, R)

    l1_diffs = []

    for K in Ks:
        print(f"\nK = {K}")

        P_hat = estimate_kernel(N, K)
        Q_hat = value_iteration(P_hat, R)

        diff = compute_l1(Q_hat, Q_star)
        l1_diffs.append(diff)

        print("L1 difference:", diff)

    print("\nResults:")
    for K, d in zip(Ks, l1_diffs):
        print(f"K={K}, L1={d}")