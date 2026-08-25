import random

def simulator(state, action, N=4):
    px, py, rx, ry = state

    if action == 1: px = max(1, px - 1)
    elif action == 2: px = min(N, px + 1)
    elif action == 3: py = max(1, py - 1)
    elif action == 4: py = min(N, py + 1)

    moves = [(0,0),(-1,0),(1,0),(0,-1),(0,1)]
    dx, dy = random.choice(moves)

    rx = min(N, max(1, rx + dx))
    ry = min(N, max(1, ry + dy))

    reward = 1 if (px == rx and py == ry) else 0

    return [px, py, rx, ry], reward


if __name__ == "__main__":
    state = [1,1,4,4]
    print(simulator(state, 2))