import numpy as np
from simulator import simulator

def estimate_kernel(N, K):
    actions = ["up","down","left","right","stay"]

    states = []
    for x1 in range(1, N+1):
        for y1 in range(1, N+1):
            for x2 in range(1, N+1):
                for y2 in range(1, N+1):
                    states.append(((x1,y1),(x2,y2)))

    state_to_idx = {state: i for i, state in enumerate(states)}

    S = len(states)
    A = len(actions)

    P_hat = np.zeros((S*A, S))

    for s_idx, state in enumerate(states):
        predator_pos, prey_pos = state

        for a_idx, action in enumerate(actions):
            row = s_idx * A + a_idx

            counts = np.zeros(S)

            for _ in range(K):
                next_pred, next_prey, _ = simulator(
                    N, predator_pos, prey_pos, action
                )

                next_state = (next_pred, next_prey)
                next_idx = state_to_idx[next_state]

                counts[next_idx] += 1

            P_hat[row] = counts / K

    return P_hat

if __name__=="__main__":
    N=5
    K=25
    p_hat=estimate_kernel(N,K)
    print(p_hat.shape)
    print(p_hat[:10])