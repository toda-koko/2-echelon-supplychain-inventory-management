import gymnasium as gym
import InfoShare_VDN_env as InfoShare_VDN_env
from gymnasium.envs.registration import register

register(
    id = "MASC-VDN-ver0", 
    entry_point = "MA_INFOshare_VDNenv:MultiAgentSupplyChainEnvVDN",
)