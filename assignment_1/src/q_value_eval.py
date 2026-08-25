import numpy as np
from sample_policy import sample_policy
from reward import build_reward
from kernel import build_kernel
from induced_kernel import induced_kernel
from induced_reward import induced_reward
import time

def Q_value_eval(pi, P, R, gamma=0.99, epsilon=1e-4, max_iter=1000):
    S, A = R.shape

    Rpi = np.sum(pi * R, axis=1)
    V = np.zeros(S)

    for _ in range(max_iter):
        PV = P.dot(V)  

        V_new = np.zeros(S)

        for s in range(S):
            total = 0
            for a in range(A):
                row = s*A + a
                total += pi[s, a] * PV[row]

            V_new[s] = Rpi[s] + gamma * total

        if np.max(np.abs(V_new - V)) < epsilon:
            V = V_new
            break

        V = V_new

    PV = P.dot(V)

    Q = np.zeros((S, A))
    for s in range(S):
        for a in range(A):
            row = s*A + a
            Q[s, a] = R[s, a] + gamma * PV[row]

    return Q
if __name__ == "__main__":
    N = 12
    P = build_kernel(N)
    R = build_reward(N)
    pi = sample_policy(N)
    t = time.time()
    Qpi = Q_value_eval(pi, P, R)
    print(Qpi.shape)
    print(Qpi[:10])
    t1 = time.time()
    print("Time taken:", t1 - t)