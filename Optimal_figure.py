import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict

# ======= Value Iteration Solver & Environment must be imported before =======
from Optimal_env_2 import CentralizedMultiEchelonSupplyChainEnv
import Optimal_register
from Optimal_train import ValueIterationSolver  

# ======= Step 1. Environment & Solver Setup =======
env = CentralizedMultiEchelonSupplyChainEnv(
    n_echelons=2,
    max_inventory=5,
    max_order=3,
    lead_time=1,
    demand_mean=2,
    demand_std=1,
    episode_length=400
)

solver = ValueIterationSolver(env, verbose=False)
V, pi = solver.solve(max_iter=50)
episode_rewards_2 = []

# ======= Step 2. Simulation Using Optimal Policy =======
def simulate_optimal_policy(env, pi, n_episodes=1):
    episode_rewards = []
    # all_rewards = []

    for ep in range(n_episodes):
        obs, info = env.reset()
        rewards = []
        done = False
        total_reward = 0

        while not done:
            state_key = []
            idx = 0
            for i in range(env.n_echelons):
                inv = int(env.inventories[i])
                pending = [int(p) for p in env.pending_orders[i]]
                state_key.append(inv)
                state_key.extend(pending)
            state_key = tuple(state_key)


            if state_key in pi:
                action = pi[state_key]
            else:
                action = env.action_space.sample()  # fallback: random

            obs, reward, terminated, truncated, info = env.step(action)
            print(f"Step {len(rewards)}: state={state_key}, action={action}, reward={reward:.2f}")
            rewards.append(reward)
            total_reward += reward
            done = terminated or truncated

        # all_rewards.append(rewards)
        episode_rewards.append(total_reward)

    # episode_rewards_2.append(episode_rewards)
    return episode_rewards

# ======= Step 3. Run Simulation =======
n_episodes = 400

f_reward = simulate_optimal_policy(env, pi, n_episodes)
f_reward_mean = np.mean(f_reward)
print(f_reward_mean)


episodes = np.arange(n_episodes)

plt.figure()
plt.plot(episodes, f_reward, label="Mean reward", color="C0")
plt.axhline(y=f_reward_mean, color='r', linestyle='--', linewidth=1.5, label='mean')
plt.xlabel("Episode")
plt.ylabel("Sum reward")
plt.title(f"Value Iteration")
plt.legend()
plt.show()


# plt.figure(figsize=(8, 5))
# plt.plot(episode_rewards, label="Immediate reward per step")
# plt.title("Episode Reward using Optimal Policy (Value Iteration)")
# plt.xlabel("Step")
# plt.ylabel("Reward")
# plt.grid(True)
# plt.legend()
# plt.tight_layout()
# plt.show()


# cumulative_rewards = np.cumsum(episode_rewards)
# plt.figure(figsize=(8, 5))
# plt.plot(cumulative_rewards, label="Cumulative reward", color="orange")
# plt.title("Cumulative Reward over Episode (Optimal Policy)")
# plt.xlabel("Step")
# plt.ylabel("Cumulative Reward")
# plt.grid(True)
# plt.legend()
# plt.tight_layout()
# plt.show()


