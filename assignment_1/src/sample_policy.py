import numpy as np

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

def manhattan_distance(pos1, pos2):
    return abs(pos1[0] - pos2[0]) + abs(pos1[1] - pos2[1])


def sample_policy(N):
    
    # Build state space
    states = []
    for x1 in range(1, N + 1):
        for y1 in range(1, N + 1):
            for x2 in range(1, N + 1):
                for y2 in range(1, N + 1):
                    states.append(((x1, y1), (x2, y2)))

    S = len(states)
    A = len(ACTIONS)

    pi = np.zeros((S, A))

    for s_idx, state in enumerate(states):
        predator_pos, prey_pos = state

        valid_actions = []
        action_distances = {}

        for a_idx, action in enumerate(ACTIONS):
            next_pos = move(predator_pos, action, N)

            if next_pos != predator_pos or action == "stay":
                valid_actions.append(action)
                action_distances[action] = manhattan_distance(next_pos, prey_pos)

        min_dist = min(action_distances[a] for a in valid_actions)
        best_actions = [a for a in valid_actions if action_distances[a] == min_dist]

        other_actions = [a for a in valid_actions if a not in best_actions]

        for action in best_actions:
            a_idx = ACTIONS.index(action)
            pi[s_idx, a_idx] += 0.5 / len(best_actions)

        if len(other_actions) > 0:
            for action in other_actions:
                a_idx = ACTIONS.index(action)
                pi[s_idx, a_idx] += 0.5 / len(other_actions)
        else:
            for action in best_actions:
                a_idx = ACTIONS.index(action)
                pi[s_idx, a_idx] += 0.5 / len(best_actions)

    return pi


if __name__ == "__main__":
    N = 12
    pi = sample_policy(N)

    print("Policy shape:", pi.shape)
    print("First 10 rows of policy matrix:")
    print(pi[:10])

    print("All rows sum to 1?", np.allclose(pi.sum(axis=1), 1.0))