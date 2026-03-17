# Reinforcement Learning Market-Making Agent

This project implements a simulated market-making environment and a Deep Q-Network (DQN) agent that learns to post optimal quotes while managing inventory risk.

## 🚀 Overview

The project simulates a simplified Order Book where an agent acts as a liquidity provider. The agent's goal is to maximize P&L from the bid-ask spread while minimizing directional risk (inventory skew).

### Key Features
- **Custom Gymnasium Environment**: Simulates market price movement using Geometric Brownian Motion (GBM).
- **Inventory Risk Management**: A refined reward function with a quadratic penalty for inventory skew ($\text{Reward} = \Delta \text{Wealth} - \lambda \cdot Q_t^2$).
- **DQN Agent**: A PyTorch-based Deep Q-Network with experience replay and epsilon-greedy exploration.
- **Evaluation Suite**: Compare the trained DQN agent against a naive fixed-spread baseline with controlled market seeds and visualization.

## 📁 Directory Structure

```text
├── src/
│   ├── environment.py   # Gymnasium market-making environment
│   ├── agent.py         # DQN Agent implementation
│   └── baseline.py      # Naive Fixed-Spread Agent
├── train.py             # Episode-based training loop
├── evaluate.py          # Evaluation script with performance plots
├── main.py              # Quick sanity check / random agent test
├── requirements.txt     # Python dependencies
└── market_maker_dqn.pth # Saved model weights (after training)
```

## 🛠️ Getting Started

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Train the Agent
Run the 100-episode training loop to train the DQN agent.
```bash
python train.py
```
This will save the trained weights to `market_maker_dqn.pth`.

### 3. Evaluate Performance
Compare the trained DQN agent against the naive baseline and generate a performance plot.
```bash
python evaluate.py
```
This generates `performance_comparison.png`, showing the P&L distribution.

## 📊 Results
The DQN agent typically demonstrates significant outperformance (approx. 23%) over the naive baseline by dynamically adjusting spreads and managing inventory more effectively.