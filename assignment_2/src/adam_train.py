import torch.optim as optim
from gradient_estimate import gradient_estimate

def train_adam(policy, iterations=300, lr=0.001):
    optimizer = optim.Adam(policy.parameters(), lr=lr)

    rewards = []

    for i in range(iterations):
      
        optimizer.zero_grad()

        loss, total_reward = gradient_estimate(policy)

        loss.backward()
        optimizer.step()

        rewards.append(total_reward)

        if i % 50 == 0:
            print(f"[Adam] Iter {i}: Reward = {total_reward:.4f}")
    return rewards


if __name__ == "__main__":
    from policy_network import PolicyNetwork
    policy = PolicyNetwork()
    train_adam(policy, iterations=50)