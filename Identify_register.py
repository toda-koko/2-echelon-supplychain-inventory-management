import gymnasium as gym
import Identify_VDN_env as Identify_VDN_env
from gymnasium.envs.registration import register

register(
    id = "MultiEchelonSupplyChainEnv-v0", 
    entry_point = "MA_OpenAI_Gym_env_re2:MultiEchelonSupplyChainEnv",
)