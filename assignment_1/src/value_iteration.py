
import numpy as np
from kernel import build_kernel
from reward import build_reward
import time
import numpy as np
from kernel import build_kernel
from reward import build_reward

def value_iteration(P, R, gamma=0.99, epsilon=1e-8):
    S, A = R.shape

    Q = np.zeros((S, A))
    it=0
    while (True):
        it=it+1
        max_Q = np.max(Q, axis=1)

        exp_next_all = P.dot(max_Q)  

        Q_new = R + gamma * exp_next_all.reshape(S, A)

        if np.max(np.abs(Q_new - Q)) < epsilon:
            print("Value Iteration converged in", it+1, "iterations")
            return Q_new

        Q = Q_new

    print("Value Iteration reached max iterations")
    return Q

if __name__ == "__main__":
    N = 12
    t=time.time()
    P=build_kernel(N)
    R=build_reward(N)
    Q_best = value_iteration(P, R)
    t1=time.time()
    print(Q_best.shape)
    print(Q_best[:10])
    print("Time taken: ", t1-t)