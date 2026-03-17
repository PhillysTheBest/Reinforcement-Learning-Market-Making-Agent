import gymnasium as gym
from gymnasium import spaces
import numpy as np

class MarketMakingEnv(gym.Env):
    """
    A simplified Market Making environment.
    Includes Inventory Skew Penalty.
    """
    metadata = {"render_modes": ["human"]}

    def __init__(self, 
                 initial_price=100.0, 
                 sigma=0.2, 
                 dt=1/252, 
                 max_steps=100,
                 max_inventory=10,
                 risk_aversion=0.05): # Adjusted lambda for visibility
        super(MarketMakingEnv, self).__init__()

        self.initial_price = initial_price
        self.sigma = sigma
        self.dt = dt
        self.max_steps = max_steps
        self.max_inventory = max_inventory
        self.risk_aversion = risk_aversion

        self.action_space = spaces.Discrete(3)
        self.observation_space = spaces.Box(
            low=np.array([0.0, -max_inventory, 0.0], dtype=np.float32),
            high=np.array([np.inf, max_inventory, 1.0], dtype=np.float32),
            dtype=np.float32
        )
        self.reset()

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        self.current_step = 0
        self.mid_price = self.initial_price
        self.inventory = 0
        self.cash = 0.0
        
        # Initialize prev_value for Mark-to-Market calculation
        self.prev_value = self.inventory * self.mid_price + self.cash
        
        return self._get_obs(), {}

    def _get_obs(self):
        time_remaining = 1.0 - (self.current_step / self.max_steps)
        return np.array([self.mid_price, self.inventory, time_remaining], dtype=np.float32)

    def _calculate_spread(self, action):
        vol_adj = self.sigma * np.sqrt(self.dt) * self.mid_price
        if action == 0: return 0.5 * vol_adj
        elif action == 1: return 1.0 * vol_adj
        else: return 2.0 * vol_adj

    def step(self, action):
        self.current_step += 1
        
        # 1. Market Movement (GBM)
        z = np.random.standard_normal()
        self.mid_price *= np.exp(-0.5 * self.sigma**2 * self.dt + self.sigma * np.sqrt(self.dt) * z)

        # 2. Quotes
        half_spread = self._calculate_spread(action) / 2.0
        bid_price = self.mid_price - half_spread
        ask_price = self.mid_price + half_spread

        # 3. Order Flow
        k = 1.0 / (self.sigma * np.sqrt(self.dt) * self.initial_price)
        prob_buy = np.exp(-k * half_spread)
        prob_sell = np.exp(-k * half_spread)

        # Inventory Skew (Market Impact)
        inventory_skew = 0.1 * (self.inventory / self.max_inventory)
        prob_buy = np.clip(prob_buy - inventory_skew, 0, 1)
        prob_sell = np.clip(prob_sell + inventory_skew, 0, 1)

        executed_buy = np.random.random() < prob_buy
        executed_sell = np.random.random() < prob_sell

        # 4. Execution
        if executed_buy and self.inventory < self.max_inventory:
            self.inventory += 1
            self.cash -= bid_price
        
        if executed_sell and self.inventory > -self.max_inventory:
            self.inventory -= 1
            self.cash += ask_price

        # 5. Reward Calculation (Mark-to-Market + Penalty)
        current_value = self.cash + (self.inventory * self.mid_price)
        raw_pnl = current_value - self.prev_value
        
        # Inventory Skew Penalty
        inventory_penalty = self.risk_aversion * (self.inventory ** 2)
        
        # Net Reward
        reward = raw_pnl - inventory_penalty
        
        self.prev_value = current_value

        # 6. Termination
        terminated = self.current_step >= self.max_steps
        truncated = False
        
        info = {
            "pnl": current_value,
            "inventory": self.inventory,
            "mid_price": self.mid_price,
            "raw_pnl": raw_pnl,
            "inventory_penalty": inventory_penalty
        }

        return self._get_obs(), reward, terminated, truncated, info