from practica2.agent import AgentSARSA
import gymnasium as gym
import time

def main():
    # 1. Setup Environment for Training
    env = gym.make("FrozenLake-v1", map_name="4x4", is_slippery=True, render_mode=None)
    
    n_states = env.observation_space.n
    n_actions = env.action_space.n
    
    print(f"States: {n_states}, Actions: {n_actions}")

    # 2. Initialize Agent
    # Alpha (learning rate): 0.1
    # Gamma (discount factor): 0.99
    agent = AgentSARSA(alpha=0.1, gamma=0.99, n_states=n_states, n_actions=n_actions)

    # 3. Train Agent
    print("Training agent...")
    agent.train(env, episodes=10000, max_steps=100, epsilon_decay=True)
    print("Training complete.")

    env.close()

    # 4. Evaluate Agent (Optional, just to see success rate)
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

    # 5. Visualize Agent
    print("Visualizing agent...")
    env_viz = gym.make("FrozenLake-v1", map_name="4x4", is_slippery=True, render_mode="human")
    
    state, _ = env_viz.reset()
    env_viz.render()
    
    terminated = False
    truncated = False
    
    while not (terminated or truncated):
        action = agent.actua(state)
        state, reward, terminated, truncated, _ = env_viz.step(action)
        time.sleep(0.5) # Slow down to see
        
    if reward == 1.0:
        print("Reached the goal!")
    else:
        print("Fell in a hole or timed out.")
        
    env_viz.close()

if __name__ == "__main__":
    main()