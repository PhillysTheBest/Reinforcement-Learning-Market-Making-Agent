import gymnasium as gym
import numpy as np
from src.environment import MarketMakingEnv

def main():
    # Initialize the environment
    env = MarketMakingEnv(max_steps=100)
    
    # Run a random agent (sanity check)
    print("--- Running Random Agent (Sanity Check) ---")
    obs, info = env.reset()
    
    print(f"{'Step':<5} | {'Price':<8} | {'Inv':<4} | {'Raw P&L':<8} | {'Penalty':<8} | {'Reward':<8}")
    print("-" * 60)
    
    total_reward = 0
    total_raw_pnl = 0
    total_penalty = 0
    
    for i in range(100):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        
        total_reward += reward
        total_raw_pnl += info['raw_pnl']
        total_penalty += info['inventory_penalty']
        
        if (i + 1) % 10 == 0:
            print(f"{i+1:<5} | {info['mid_price']:<8.2f} | {info['inventory']:<4} | {info['raw_pnl']:<8.2f} | {info['inventory_penalty']:<8.2f} | {reward:<8.2f}")
        
        if terminated:
            break
            
    print("-" * 60)
    print(f"Final Total Reward: {total_reward:.2f}")
    print(f"Total Raw P&L:     {total_raw_pnl:.2f}")
    print(f"Total Penalty:     {total_penalty:.2f}")
    print(f"Final Info: {info}")

if __name__ == "__main__":
    main()