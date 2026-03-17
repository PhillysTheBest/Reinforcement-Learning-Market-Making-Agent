import numpy as np
import torch
from src.environment import MarketMakingEnv
from src.agent import DQNAgent

def train_agent():
    # Parameters
    max_episodes = 100
    eps_start = 1.0
    eps_end = 0.01
    eps_decay = (eps_start - eps_end) / max_episodes
    
    # Initialize Env and Agent
    env = MarketMakingEnv(max_steps=100)
    agent = DQNAgent(state_dim=3, action_dim=3)
    
    epsilon = eps_start
    target_update_freq = 5
    
    print(f"Starting training for {max_episodes} episodes...")
    
    for episode in range(max_episodes):
        state, info = env.reset()
        episode_reward = 0
        losses = []
        
        for t in range(env.max_steps):
            # Select action
            action = agent.act(state, epsilon=epsilon)
            
            # Step environment
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            
            # Store in memory
            agent.memory.push(state, action, reward, next_state, done)
            
            # Train
            loss = agent.train()
            if loss:
                losses.append(loss)
                
            state = next_state
            episode_reward += reward
            
            if done:
                break
        
        # Decay epsilon
        epsilon = max(eps_end, epsilon - eps_decay)
        
        # Update target network
        if episode % target_update_freq == 0:
            agent.update_target_network()
            
        if (episode + 1) % 10 == 0:
            avg_loss = np.mean(losses) if losses else 0
            print(f"Episode {episode+1:3d} | Epsilon: {epsilon:.2f} | Reward: {episode_reward:7.2f} | P&L: {info['pnl']:7.2f} | Loss: {avg_loss:.4f}")

    print("\nTraining Complete!")
    
    # Save the model
    torch.save(agent.policy_net.state_dict(), "market_maker_dqn.pth")
    print("Model saved to market_maker_dqn.pth")

if __name__ == "__main__":
    train_agent()
