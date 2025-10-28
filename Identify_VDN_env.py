import gymnasium as gym
from gymnasium import spaces
import numpy as np

class MultiEchelonSupplyChainEnv(gym.Env):
    """
    Multi-Echelon Supply Chain Environment
    - Each agent observes only its own state
    - pending orders represent the quantity of inventory expected to arrive in the future
    """
    metadata = {'render_modes': ['human']}

    def __init__(
        self,
        n_echelons=2,
        max_inventory=5,
        max_order=3,
        demand_mean=2,
        demand_std=1,
        holding_cost=0.1,
        stockout_cost_retailer=0.2,
        stockout_cost_upstream=0.2,
        lead_time=1,
        episode_length=400,
        render_mode=None,
        seed=None
    ):
        super().__init__()
        self.n_echelons = n_echelons
        self.max_inventory = max_inventory
        self.max_order = max_order
        self.demand_mean = demand_mean
        self.demand_std = demand_std
        self.holding_cost = holding_cost
        self.stockout_cost_retailer = stockout_cost_retailer
        self.stockout_cost_upstream = stockout_cost_upstream
        self.lead_time = lead_time
        self.episode_length = episode_length
        self.current_step = 0
        self.render_mode = render_mode

        # action
        self.action_space = spaces.Tuple(
            [spaces.Discrete(self.max_order + 1) for _ in range(self.n_echelons)]
        )

        # state
        self.observation_space = spaces.Tuple(
            [
                spaces.Box(
                    low=0,
                    high=self.max_inventory,
                    shape=(1 + self.lead_time,),
                    dtype=np.float32
                )
                for _ in range(self.n_echelons)
            ]
        )

        self.rng = np.random.default_rng(seed)
        self.reset(seed=seed)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.current_step = 0
        self.inventories = np.zeros(self.n_echelons, dtype=np.int32) + self.max_inventory // 2
        self.pending_orders = [
            np.zeros(self.lead_time, dtype=np.int32) for _ in range(self.n_echelons)
        ]
        self.last_demand = int(self.rng.normal(self.demand_mean, self.demand_std))
        obs = self._get_observation()
        info = {}
        return obs, info

    def _get_observation(self):
        obs = []
        for i in range(self.n_echelons):
            o = np.concatenate(([self.inventories[i]], self.pending_orders[i]))
            obs.append(o.astype(np.float32))
        return tuple(obs)

    def step(self, actions):
        rewards = []
        info = {}

        # Step 1
        demand = int(np.round(self.rng.normal(self.demand_mean, self.demand_std)))
        demand = max(0, min(demand, self.max_order)) # 下限と上限の設定

        # Step 2
        inbound_shipments = [0] * self.n_echelons
        for i in range(self.n_echelons):
            inbound_shipments[i] = self.pending_orders[i][0]
            self.pending_orders[i][:-1] = self.pending_orders[i][1:]
            self.pending_orders[i][-1] = 0

        # Step 3
        for i in range(self.n_echelons):
            self.inventories[i] += inbound_shipments[i]

        # Step 4
        next_downstream_order = demand 
        actual_shipments = [0] * self.n_echelons

        for i in reversed(range(self.n_echelons)):
            # Orders are restricted to max_order
            intended_order = int(np.clip(next_downstream_order, 0, self.max_order))
            fulfilled = min(self.inventories[i], intended_order)
            stockout = intended_order - fulfilled
            self.inventories[i] -= fulfilled
            actual_shipments[i] = fulfilled

            # cost
            holding_cost = self.holding_cost * self.inventories[i]
            if i == self.n_echelons - 1:
                
                stockout_cost = self.stockout_cost_retailer * stockout
            else:
                
                stockout_cost = self.stockout_cost_upstream * stockout
            reward = -(holding_cost + stockout_cost)
            rewards.insert(0, reward)

            # actions[i]
            next_downstream_order = int(actions[i])

        # Step 5
        for i in range(1, self.n_echelons):
            self.pending_orders[i][-1] = actual_shipments[i - 1]

        # Assume the upstream node (i=0) is supplied externally (infinite supply).
        self.pending_orders[0][-1] = actions[0]

        # Step 6
        self.current_step += 1
        terminated = False
        truncated = self.current_step >= self.episode_length

        obs = self._get_observation()
        return obs, tuple(rewards), terminated, truncated, info

    def render(self):
        for i in range(self.n_echelons):
            print(f"Echelon {i}, Inventory: {self.inventories[i]}, Pending Orders: {self.pending_orders[i]}")


if __name__ == "__main__":
    # Example usage
    env = MultiEchelonSupplyChainEnv()
    obs, info = env.reset()
    done = False
    while not done:
        actions = tuple(env.rng.integers(0, env.max_order + 1, size=env.n_echelons))
        obs, rewards, terminated, truncated, info = env.step(actions)
        env.render()
        print(f"Rewards: {rewards}\n")
        done = terminated or truncated