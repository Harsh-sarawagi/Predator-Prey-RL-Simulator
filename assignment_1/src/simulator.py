import random

def simulator(N, predator_pos, prey_pos, predator_action):
    x1, y1 = predator_pos
    x2, y2 = prey_pos

    if predator_action == "up":
        x1 -= 1
    elif predator_action == "down":
        x1 += 1
    elif predator_action == "left":
        y1 -= 1
    elif predator_action == "right":
        y1 += 1
    else :
        pass

    if x1 < 1 or x1 > N or y1 < 1 or y1 > N:
        x1, y1 = predator_pos

    next_predator_pos = (x1, y1)

    prey_action = random.choice(["up", "down", "left", "right", "stay"])

    if prey_action == "up":
        x2 -= 1
    elif prey_action == "down":
        x2 += 1
    elif prey_action == "left":
        y2 -= 1
    elif prey_action == "right":
        y2 += 1
    elif prey_action == "stay":
        pass
    if x2 < 1 or x2 > N or y2 < 1 or y2 > N:
        x2, y2 = prey_pos

    moved_prey_pos = (x2, y2)

    if next_predator_pos == moved_prey_pos:
        reward = 1

        all_cells = []
        for i in range(1, N + 1):
            for j in range(1, N + 1):
                if (i, j) != next_predator_pos:
                    all_cells.append((i, j))

        next_prey_pos = random.choice(all_cells)

    else:
        reward = 0
        next_prey_pos = moved_prey_pos

    return next_predator_pos, next_prey_pos, reward

if __name__=="__main__":
    N = 5
    predator_pos = (2, 4)
    prey_pos = (2, 4)
    predator_action = "right"

    next_predator, next_prey, reward = simulator(N, predator_pos, prey_pos, predator_action)

    print("Predator:", next_predator)
    print("Prey:", next_prey)
    print("Reward:", reward)