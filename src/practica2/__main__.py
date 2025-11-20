from practica2.agentSARSA import AgentSARSA
from practica2.agentQ import AgentQ
from practica2.agentMonteCarlo import AgentMonteCarlo
from practica2.agentGenetico import AgentGenetico
import gymnasium as gym
import time
import numpy as np

def train_and_evaluate(agent_class, name, episodes=10000, max_steps=100, render=False):
    print(f"\n--- {name} ---")
    
    # 1. Setup Environment for Training
    env = gym.make("FrozenLake-v1", map_name="4x4", is_slippery=True, render_mode=None)
    n_states = env.observation_space.n
    n_actions = env.action_space.n
    
    # 2. Initialize Agent
    if agent_class == AgentGenetico:
        agent = agent_class(n_states=n_states, n_actions=n_actions, population_size=50, mutation_rate=0.1)
    else:
        agent = agent_class(alpha=0.1, gamma=0.99, n_states=n_states, n_actions=n_actions)

    # 3. Train Agent
    print(f"Training {name}...")
    start_time = time.time()
    
    if agent_class == AgentGenetico:
        # Genetic Algorithm uses generations
        # Map episodes to generations roughly
        generations = episodes // 10 # Example scaling
        agent.train(env, generations=generations, episodes_per_eval=5)
    else:
        agent.train(env, episodes=episodes, max_steps=max_steps, epsilon_decay=True)
        
    print(f"Training complete in {time.time() - start_time:.2f}s")
    env.close()

    # 4. Evaluate Agent
    env_eval = gym.make("FrozenLake-v1", map_name="4x4", is_slippery=True, render_mode=None)
    success_count = 0
    eval_episodes = 100
    
    for _ in range(eval_episodes):
        state, _ = env_eval.reset()
        terminated = False
        truncated = False
        
        while not (terminated or truncated):
            action = agent.actua(state)
            state, reward, terminated, truncated, _ = env_eval.step(action)
            if terminated and reward == 1.0:
                success_count += 1
                
    print(f"Success rate over {eval_episodes} episodes: {success_count/eval_episodes*100}%")
    env_eval.close()

    # 5. Visualize Agent (Optional)
    if render:
        print(f"Visualizing {name}...")
        env_viz = gym.make("FrozenLake-v1", map_name="4x4", is_slippery=True, render_mode="human")
        
        state, _ = env_viz.reset()
        env_viz.render()
        
        terminated = False
        truncated = False
        
        while not (terminated or truncated):
            action = agent.actua(state)
            state, reward, terminated, truncated, _ = env_viz.step(action)
            time.sleep(0.5)
            
        if reward == 1.0:
            print("Reached the goal!")
        else:
            print("Fell in a hole or timed out.")
            
        env_viz.close()

def main():
    # Train and evaluate SARSA
    train_and_evaluate(AgentSARSA, "SARSA", render=True)
    
    # Train and evaluate Q-Learning
    train_and_evaluate(AgentQ, "Q-Learning", render=True)

    # Train and evaluate Monte Carlo
    train_and_evaluate(AgentMonteCarlo, "Monte Carlo", render=True)

    # Train and evaluate Genetic Algorithm
    # Fewer episodes/generations for GA as it evaluates multiple times per generation
    train_and_evaluate(AgentGenetico, "Genetic Algorithm", episodes=500, render=True)

if __name__ == "__main__":
    main()