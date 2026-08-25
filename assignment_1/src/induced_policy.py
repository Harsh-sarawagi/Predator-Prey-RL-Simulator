
import numpy as np
from value_iteration import value_iteration
from reward import build_reward
from kernel import build_kernel

def induced_policy(Q):
    
    S, A = Q.shape
    pi = np.zeros((S, A))

    best_actions = np.argmax(Q, axis=1)

    for s in range(S):
        pi[s, best_actions[s]] = 1.0

    return pi

if __name__== "__main__":
    N=4
    P=build_kernel(N)
    R=build_reward(N)
    Q=value_iteration(P,R)
    pi = induced_policy(Q)

    print(pi.shape)
    print(pi[:10])