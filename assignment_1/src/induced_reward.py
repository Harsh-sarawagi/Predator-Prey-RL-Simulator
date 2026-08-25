import numpy as np
from sample_policy import sample_policy
from reward import build_reward

def induced_reward(Pi,R):
    S, A = R.shape
    Rpi = np.zeros((S,1))
    for s in range(S):
        for a in range(A):
            Rpi[s] += Pi[s,a]*R[s,a]
    return Rpi

if __name__=="__main__":
    N=12
    Pi=sample_policy(N)
    R=build_reward(N)
    Rpi=induced_reward(Pi, R)
    print(Rpi.shape)
    print(Rpi)
