import torch.optim as optim
import torch
from gradient_estimate import gradient_estimate

def simple_SGA(policy, iterations=300, lr=0.01):
    rewards = []

    for i in range(iterations):
        # zero gradients
        for param in policy.parameters():
            if param.grad is not None:
                param.grad.zero_()

        loss, total_reward = gradient_estimate(policy)

        loss.backward()

        with torch.no_grad():
            for param in policy.parameters():
                param -= lr * param.grad 

        rewards.append(total_reward)

        if i % 50 == 0:
            print(f"[SGA] Iter {i}: Reward = {total_reward:.4f}")

    return rewards


if __name__ == "__main__":
    from policy_network import PolicyNetwork
    policy = PolicyNetwork()
    simple_SGA(policy, iterations=50)