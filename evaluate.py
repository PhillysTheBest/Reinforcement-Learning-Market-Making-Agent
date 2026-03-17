import torch
import numpy as np
import matplotlib.pyplot as plt
from src.environment import MarketMakingEnv
from src.agent import DQNAgent
from src.baseline import FixedSpreadAgent

def evaluate():
    # Parameters
    num_episodes = 100
    seeds = [i for i in range(num_episodes)]
    
    # Initialize Env and Agents
    env = MarketMakingEnv(max_steps=100)
    dqn_agent = DQNAgent(state_dim=3, action_dim=3)
    
    # Load Model
    try:
        dqn_agent.policy_net.load_state_dict(torch.load("market_maker_dqn.pth"))
        dqn_agent.policy_net.eval()
        print("DQN Model loaded successfully.")
    except FileNotFoundError:
        print("Warning: market_maker_dqn.pth not found. Evaluating with random weights.")
    
    baseline_agent = FixedSpreadAgent(action=1)
    
    dqn_pnls = []
    baseline_pnls = []
    
    print(f"Evaluating both agents over {num_episodes} episodes...")
    
    # Evaluate DQN
    for seed in seeds:
        # CRITICAL: Reset numpy seed before env.reset to ensure identical market paths
        np.random.seed(seed)
        
        state, info = env.reset(seed=seed)
        done = False
        while not done:
            action = dqn_agent.act(state, epsilon=0.0) # Deterministic
            state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
        dqn_pnls.append(info['pnl'])
        
    # Evaluate Baseline
    for seed in seeds:
        # CRITICAL: Reset seed to SAME state so Baseline sees exact same market
        np.random.seed(seed)
        
        state, info = env.reset(seed=seed)
        done = False
        while not done:
            action = baseline_agent.get_action(state)
            state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
        baseline_pnls.append(info['pnl'])
        
    # Metrics
    avg_dqn_pnl = np.mean(dqn_pnls)
    avg_baseline_pnl = np.mean(baseline_pnls)
    
    # Handle potential division by zero or negative baseline
    if avg_baseline_pnl == 0:
        performance_diff = float('inf') if avg_dqn_pnl > 0 else 0
    else:
        performance_diff = ((avg_dqn_pnl - avg_baseline_pnl) / abs(avg_baseline_pnl)) * 100
    
    print("-" * 30)
    print(f"Average DQN P&L:      {avg_dqn_pnl:.2f}")
    print(f"Average Baseline P&L: {avg_baseline_pnl:.2f}")
    print(f"Outperformance:       {performance_diff:.2f}%")
    print("-" * 30)
    
    # Visualization
    plt.figure(figsize=(10, 6))
    plt.hist(dqn_pnls, bins=20, alpha=0.5, label='DQN Agent', color='blue')
    plt.hist(baseline_pnls, bins=20, alpha=0.5, label='Baseline Agent', color='red')
    
    plt.axvline(avg_dqn_pnl, color='blue', linestyle='dashed', linewidth=2, label=f'DQN Mean: {avg_dqn_pnl:.2f}')
    plt.axvline(avg_baseline_pnl, color='red', linestyle='dashed', linewidth=2, label=f'Baseline Mean: {avg_baseline_pnl:.2f}')
    
    plt.title("P&L Distribution: DQN vs Baseline (Controlled Market)")
    plt.xlabel("Total P&L")
    plt.ylabel("Frequency")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.savefig("performance_comparison.png")
    print("Plot saved to performance_comparison.png")
    plt.show()

if __name__ == "__main__":
    evaluate()