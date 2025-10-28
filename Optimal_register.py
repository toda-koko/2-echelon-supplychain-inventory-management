import gymnasium as gym
import Optimal_env_2
from gymnasium.envs.registration import register

register(
    id = "Optimal-v0", 
    entry_point = "Optimal_env_2:CentralizedSupplyChainEnv",
)