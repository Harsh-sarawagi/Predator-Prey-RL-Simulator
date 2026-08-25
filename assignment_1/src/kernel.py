import numpy as np
from scipy.sparse import csr_matrix   

ACTIONS = ["up", "down", "left", "right", "stay"]

def move(pos, action, N):

    x, y = pos
    if action == "up":
        x -= 1
    elif action == "down":
        x += 1
    elif action == "left":
        y -= 1
    elif action == "right":
        y += 1
    elif action == "stay":
        pass

    if x < 1 or x > N or y < 1 or y > N:
        return pos

    return (x, y)

def get_transitions(state, predator_action, N):

    predator_pos, prey_pos = state
    next_predator_pos = move(predator_pos, predator_action, N)
    transitions = []

    for prey_action in ACTIONS:
        moved_prey_pos = move(prey_pos, prey_action, N)

        if next_predator_pos == moved_prey_pos:
            valid_respawn_cells = [
                (i, j)
                for i in range(1, N + 1)
                for j in range(1, N + 1)
                if (i, j) != next_predator_pos
            ]

            prob = (1 / 5) * (1 / len(valid_respawn_cells))

            for new_prey_pos in valid_respawn_cells:
                next_state = (next_predator_pos, new_prey_pos)
                transitions.append((next_state, prob, 1))

        else:
            next_state = (next_predator_pos, moved_prey_pos)
            transitions.append((next_state, 1 / 5, 0))

    return transitions

def build_kernel(N):
    states = []
    for x1 in range(1, N + 1):
        for y1 in range(1, N + 1):
            for x2 in range(1, N + 1):
                for y2 in range(1, N + 1):
                    states.append(((x1, y1), (x2, y2)))

    state_to_idx = {state: i for i, state in enumerate(states)}

    S = len(states)
    A = len(ACTIONS)

    rows = []
    cols = []
    data = []

    for s_idx, state in enumerate(states):
        for a_idx, action in enumerate(ACTIONS):
            row = s_idx * A + a_idx

            transitions = get_transitions(state, action, N)

            for next_state, prob, _ in transitions:
                next_idx = state_to_idx[next_state]

                rows.append(row)
                cols.append(next_idx)
                data.append(prob)

    P_sparse = csr_matrix((data, (rows, cols)), shape=(S*A, S))

    return P_sparse


if __name__ == "__main__":
    N = 12
    P = build_kernel_sparse(N)

    print("Kernel shape:", P.shape)

    row_sums = np.array(P.sum(axis=1)).flatten()
    print("All rows sum to 1?", np.allclose(row_sums, 1.0))