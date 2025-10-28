import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from collections import deque
import random
import matplotlib.pyplot as plt

import gymnasium as gym

import Identify_register 
from Identify_VDN_env import MultiEchelonSupplyChainEnv

# ----- Q-Network -----
class QNet(nn.Module):
    def __init__(self, obs_dim, n_actions, hidden_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_actions)
        ) 
    def forward(self, x):
        return self.net(x)

# ----- Experience Replay -----
class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)
    def push(self, *args):
        self.buffer.append(tuple(a.copy() if isinstance(a, np.ndarray) else a for a in args))
    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        return map(np.array, zip(*batch))
    def __len__(self):
        return len(self.buffer)

# ----- Main Training Loop -----
def train_vdn(seed):
    # seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    # --- Parameter ---
    n_echelons = 2
    n_episodes = 400
    episode_length = 400
    gamma = 0.99
    epsilon_start = 1.0
    epsilon_end = 0.05
    epsilon_decay = 5000
    batch_size = 64
    replay_capacity = 10000
    lr = 1e-3
    target_update = 200

    env = MultiEchelonSupplyChainEnv(n_echelons=n_echelons, episode_length=episode_length, seed = seed)
    obs_dim = env.observation_space[0].shape[0]
    n_actions = env.action_space[0].n

    # Qnet of each agents
    q_nets = [QNet(obs_dim, n_actions) for _ in range(n_echelons)]
    target_q_nets = [QNet(obs_dim, n_actions) for _ in range(n_echelons)]
    for i in range(n_echelons):
        target_q_nets[i].load_state_dict(q_nets[i].state_dict())
    optimizers = [optim.Adam(q_nets[i].parameters(), lr=lr) for i in range(n_echelons)]

    buffer = ReplayBuffer(replay_capacity)

    steps = 0
    epsilon = epsilon_start
    sum_reward = []

    for episode in range(n_episodes): 
        obs_all, _ = env.reset()
        episode_reward = 0
        for t in range(episode_length):
            obs_tensor = [torch.tensor(obs, dtype=torch.float32).unsqueeze(0) for obs in obs_all]
            actions = []
            for i in range(n_echelons): 
                if np.random.rand() < epsilon:
                    action = env.action_space[i].sample()
                else:
                    with torch.no_grad():
                        q = q_nets[i](obs_tensor[i])
                        action = int(torch.argmax(q).item())
                actions.append(action)
            next_obs_all, rewards, terminated, truncated, _ = env.step(actions)
            buffer.push(obs_all, actions, rewards, next_obs_all, terminated or truncated)
            obs_all = next_obs_all
            episode_reward += sum(rewards)
            steps += 1

            # epsilon decay
            epsilon = max(epsilon_end, epsilon_start - (epsilon_start - epsilon_end) * steps / epsilon_decay)

            # VDN
            if len(buffer) >= batch_size:
                batch_obs, batch_actions, batch_rewards, batch_next_obs, batch_dones = buffer.sample(batch_size)
                # obs: [B, n_echelons, obs_dim]
                # actions: [B, n_echelons]
                # rewards: [B, n_echelons]
                # next_obs: [B, n_echelons, obs_dim]
                batch_size_actual = len(batch_dones)

                # Q・TargetQ・rewards
                q_tot = torch.zeros(batch_size_actual)
                next_q_tot = torch.zeros(batch_size_actual)
                reward_tot = torch.zeros(batch_size_actual)
                dones = torch.tensor(batch_dones, dtype=torch.float32)

                for i in range(n_echelons):
                    obs_i = torch.tensor(np.stack([obs[i] for obs in batch_obs]), dtype=torch.float32)
                    next_obs_i = torch.tensor(np.stack([obs[i] for obs in batch_next_obs]), dtype=torch.float32)
                    actions_i = torch.tensor([a[i] for a in batch_actions], dtype=torch.long).unsqueeze(1)
                    rewards_i = torch.tensor([r[i] for r in batch_rewards], dtype=torch.float32)

                    # Q of each agent
                    q_values = q_nets[i](obs_i).gather(1, actions_i).squeeze(1)
                    # target Q
                    with torch.no_grad():
                        next_q = target_q_nets[i](next_obs_i).max(1)[0]

                    q_tot += q_values
                    next_q_tot += next_q
                    reward_tot += rewards_i

                # Create the target Q
                target_tot = reward_tot + (1 - dones) * gamma * next_q_tot
                loss = nn.functional.mse_loss(q_tot, target_tot)

                for opt in optimizers:
                    opt.zero_grad()
                loss.backward()
                for opt in optimizers:
                    opt.step()

                # target network update
                if steps % target_update == 0:
                    for i in range(n_echelons):
                        target_q_nets[i].load_state_dict(q_nets[i].state_dict())

            if terminated or truncated:
                break

        if episode % 10 == 0 or episode == n_episodes - 1:
            print(f"Episode {episode}, rewards: {episode_reward}")
        sum_reward.append(episode_reward)

    print("Training finished!")
    return sum_reward

n_runs = 5
n_episodes = 400

all_rewards = []

for run in range(n_runs):
    print(f"{run + 1}回目")
    seed = 1000 + run 
    reward = train_vdn(seed)
    all_rewards.append(reward)

all_rewards = np.array(all_rewards)  # shape: [n_runs, n_episodes]

# range
mean_curve = np.mean(all_rewards, axis=0)
min_curve = np.min(all_rewards, axis=0)
max_curve = np.max(all_rewards, axis=0)

episodes = np.arange(n_episodes)

plt.figure()
plt.plot(episodes, mean_curve, label="Mean reward", color="C0")
plt.fill_between(episodes, min_curve, max_curve, color="C0", alpha=0.2, label="Min/Max range")
plt.xlabel("Episode")
plt.ylabel("Sum reward")
plt.title(f"VDN Learning Curve ({n_runs} runs)")
plt.legend()
plt.show()

plt.figure()
plt.plot(episodes, mean_curve, label="Mean reward", color="C0")
plt.fill_between(episodes, min_curve, max_curve, color="C0", alpha=0.2, label="Min/Max range")
# plt.axhline(y=-46.622, color='r', linestyle='--', linewidth=1.5, label='Value Iteration')
plt.xlabel("Episode")
plt.ylabel("Sum reward")
plt.ylim(-200, 0)
plt.title(f"VDN Learning Curve ({n_runs} runs)")
plt.legend()
plt.show()

# if __name__ == "__main__":
#     train_vdn()