import numpy as np
import time
import matplotlib.pyplot as plt
from sample_policy import sample_policy
from kernel import build_kernel
from reward import build_reward
from state_value_eval import state_value_eval


def get_states(N):
    states = []
    for x1 in range(1, N+1):
        for y1 in range(1, N+1):
            for x2 in range(1, N+1):
                for y2 in range(1, N+1):
                    states.append(((x1,y1),(x2,y2)))
    return states

Ns = [4, 6, 8, 10, 12]
values = []
times = []

for N in Ns:
    print(f"\nRunning for N = {N}")

    start_time = time.perf_counter()
    pi = sample_policy(N)
    P=build_kernel(N)
    R=build_reward(N)
    Vpi = state_value_eval(pi,P, R)
    end_time = time.perf_counter()

    runtime = end_time - start_time
    times.append(runtime)

    states = get_states(N)
    state_to_idx = {state:i for i,state in enumerate(states)}

    init_state = ((1,1),(N,N))
    idx = state_to_idx[init_state]

    values.append(Vpi[idx][0])

    print("Value:", Vpi[idx][0])
    print("Time:", runtime)

plt.figure()
plt.plot(Ns, values, marker='o')
plt.xlabel("N")
plt.ylabel("State Value Vπ((1,1),(N,N))")
plt.title("State Value vs N")
plt.grid()
plt.show()

plt.figure()
plt.plot(Ns, times, marker='o')
plt.xlabel("N")
plt.ylabel("Runtime (seconds)")
plt.title("Runtime vs N")
plt.grid()
plt.show()