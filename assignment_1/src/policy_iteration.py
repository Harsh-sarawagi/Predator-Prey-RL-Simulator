
import numpy as np
from kernel import build_kernel
from reward import build_reward
from q_value_eval import Q_value_eval
import time

def policy_iteration(N, P, R, max_iter=100):
    actions = ["up","down","left","right","stay"]

    states = []
    for x1 in range(1, N+1):
        for y1 in range(1, N+1):
            for x2 in range(1, N+1):
                for y2 in range(1, N+1):
                    states.append(((x1,y1),(x2,y2)))

    S = len(states)
    A = len(actions)

    pi = np.ones((S, A)) / A

    start_time = time.time()

    for it in range(max_iter):

        Q = Q_value_eval(pi, P, R)

        pi_new = np.zeros((S, A))

        for s in range(S):
            best = np.max(Q[s])
            best_actions = np.where(np.abs(Q[s] - best) < 1e-6)[0]

            pi_new[s, best_actions[0]] = 1.0

        if np.allclose(pi, pi_new):
            end_time = time.time()
            print("Policy converged in", it+1, "iterations")
            print("Time taken:", end_time - start_time, "seconds")
            return Q

        pi = pi_new

    end_time = time.time()
    print("Reached max iterations")
    print("Time taken:", end_time - start_time, "seconds")
    return Q


if __name__ == "__main__":
    N = 4
    P=build_kernel(N)
    R=build_reward(N)
    Qpi = policy_iteration( P, R)

    print(Qpi.shape)
    print(Qpi[:10])