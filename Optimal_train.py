import numpy as np
import math
from itertools import product
from collections import defaultdict

class ValueIterationSolver:
    """
    Value Iteration for Centralized Multi-Echelon Supply Chain Environment

    """

    def __init__(
        self,
        env,
        gamma=0.95,
        theta=1e-4,
        demand_max=None,
        verbose=False
    ):
        self.env = env
        self.gamma = gamma
        self.theta = theta
        self.verbose = verbose

        self.N = env.n_echelons
        self.inv_max = env.max_inventory
        self.order_max = env.max_order
        self.L = env.lead_time
        self.holding_cost = env.holding_cost
        self.stockout_cost_retailer = env.stockout_cost_retailer
        self.stockout_cost_upstream = env.stockout_cost_upstream

        self.demand_max = demand_max if demand_max is not None else env.max_order


        state_components = []
        for _ in range(self.N):
            state_components.append(range(self.inv_max + 1))  # inventory
            for _ in range(self.L):
                state_components.append(range(self.order_max + 1))  # pending orders
        self.state_space = list(product(*state_components))

        # action
        self.action_space = list(product(*([range(self.order_max + 1)] * self.N)))

        self.demand_probs = self._demand_probabilities()


    # demand
    def _demand_probabilities(self):
        probs = np.zeros(self.demand_max + 1)
        mean = self.env.demand_mean
        std = self.env.demand_std
        for d in range(self.demand_max + 1):
            lower = d - 0.5
            upper = d + 0.5
            cdf_upper = self._normal_cdf(upper, mean, std) if d < self.demand_max else 1.0
            cdf_lower = self._normal_cdf(lower, mean, std) if d > 0 else 0.0
            probs[d] = cdf_upper - cdf_lower
        probs /= probs.sum()
        return probs

    def _normal_cdf(self, x, mean, std):
        return 0.5 * (1 + math.erf((x - mean) / (std * math.sqrt(2))))


    def _next_state_reward(self, state, action, demand):
        invs = []
        pos = []
        idx = 0
        for _ in range(self.N):
            inv = state[idx]; idx += 1
            pending = list(state[idx:idx + self.L]); idx += self.L
            invs.append(inv)
            pos.append(pending)

        # Step 1
        inbound_shipments = [po[0] for po in pos]
        for i in range(self.N):
            pos[i] = pos[i][1:] + [0]

        # Step 2
        for i in range(self.N):
            invs[i] = min(invs[i] + inbound_shipments[i], self.inv_max)

        # Step 3
        next_downstream_order = demand
        reward = 0.0
        for i in reversed(range(self.N)):
            intended = min(next_downstream_order, self.order_max)
            fulfilled = min(invs[i], intended)
            stockout = intended - fulfilled
            invs[i] -= fulfilled

            holding_cost = self.holding_cost * invs[i]
            if i == self.N - 1:
                stockout_cost = self.stockout_cost_retailer * stockout
            else:
                stockout_cost = self.stockout_cost_upstream * stockout
            cost = holding_cost + stockout_cost
            reward -= cost  

            next_downstream_order = action[i]

        # Step 4
        for i in range(1, self.N):
            pos[i][-1] = min(action[i - 1], self.order_max)
        pos[0][-1] = int(action[0])

        # Step 5
        next_state = []
        for i in range(self.N):
            next_state.append(invs[i])
            next_state.extend(pos[i])
        return tuple(next_state), reward

    # -------------------------------
    # Value Iteration
    # -------------------------------
    def solve(self, max_iter=1000):
        V = defaultdict(float)
        pi = {}

        for it in range(max_iter):
            delta = 0.0
            for s in self.state_space:
                v_old = V[s]
                best_v = -np.inf
                best_a = None
                for a in self.action_space:
                    total = 0.0
                    for d, p_d in enumerate(self.demand_probs):
                        ns, r = self._next_state_reward(s, a, d)
                        total += p_d * (r + self.gamma * V[ns])
                    if total > best_v:
                        best_v = total
                        best_a = a
                V[s] = best_v
                pi[s] = best_a
                delta = max(delta, abs(v_old - best_v))
            if self.verbose:
                print(f"Iter {it}, Δ={delta:.6f}")
            if delta < self.theta:
                print(f"Converged at iteration {it}")
                break

        return V, pi


if __name__ == "__main__":
    from Optimal_env_2 import CentralizedMultiEchelonSupplyChainEnv
    import Optimal_register

    # Validation
    env = CentralizedMultiEchelonSupplyChainEnv(
        n_echelons=2,
        max_inventory=3,
        max_order=3,
        lead_time=1,
        demand_mean=2,
        demand_std=1,
        episode_length=400
    )

    solver = ValueIterationSolver(env, verbose=True)
    V, pi = solver.solve(max_iter=500)

    for s in list(pi.keys())[:10]:
        print(f"State: {s}, Best Action: {pi[s]}, Value: {V[s]:.2f}")