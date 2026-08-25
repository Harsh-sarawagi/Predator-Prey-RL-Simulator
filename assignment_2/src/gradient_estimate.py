import torch
from simulator import simulator
from policy_network import PolicyNetwork

def gradient_estimate(policy, episodes=50, gamma=0.99, horizon=50):
    total_loss = 0
    total_reward = 0 

    for _ in range(episodes):
        state = [1,1,4,4]

        log_probs = []
        rewards = []

        for _ in range(horizon):
            s = torch.tensor(state, dtype=torch.float32)

            probs = policy(s).squeeze()
            dist = torch.distributions.Categorical(probs)

            action = dist.sample()
            next_state, reward = simulator(state, action.item())

            log_probs.append(dist.log_prob(action))  
            rewards.append(reward)

            state = next_state

        total_reward += sum(rewards)   

        G = 0
        returns = []
        for r in reversed(rewards):
            G = r + gamma * G
            returns.insert(0, G)

        returns = torch.tensor(returns, dtype=torch.float32)

        for log_prob, G in zip(log_probs, returns):
            total_loss += -log_prob * G

    total_loss = total_loss / episodes
    total_reward = total_reward / episodes  

    return total_loss, total_reward

if __name__ == "__main__":
    from policy_network import PolicyNetwork
    policy = PolicyNetwork()
    loss = gradient_estimate(policy)
    print(loss)