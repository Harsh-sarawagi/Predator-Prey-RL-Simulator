import numpy as np
from reward import build_reward
from kernel import build_kernel
from induced_kernel import induced_kernel
from induced_reward import induced_reward
from sample_policy import sample_policy

def state_value_eval(pi, P, R, gamma=0.99, epsilon=1e-4, max_iter=1000):

    S, A = pi.shape

    Ppi = induced_kernel(pi, P)          
    Rpi = induced_reward(pi, R).flatten()  

    V = np.zeros(S)

    for _ in range(max_iter):
        V_new = Rpi + gamma * (Ppi @ V)

        if np.max(np.abs(V_new - V)) < epsilon:
            V = V_new
            break

        V = V_new

    return V.reshape(-1, 1)
if __name__=="__main__":
    N=12
    pi=sample_policy(N)
    P=build_kernel(N)
    R=build_reward(N)
    Vpi=state_value_eval(pi,P,R)
    print(Vpi.shape)
    print(Vpi[:10])