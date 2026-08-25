import numpy as np
from sample_policy import sample_policy
from kernel import build_kernel

import numpy as np

def induced_kernel(pi, P):
    
    S, A = pi.shape

    Ppi = np.zeros((S, S))

    for s in range(S):
        for a in range(A):
            row = s*A + a
            Ppi[s] += pi[s, a] * P[row]

    return Ppi
if __name__=="__main__":
    N=12
    pi=sample_policy(N)
    p=build_kernel(N)
    Ppi=induced_kernel(pi,p)
    print(Ppi.shape)
    print(Ppi[:2])
