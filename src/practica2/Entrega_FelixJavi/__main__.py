import typer
from typing import Optional
from practica2.agentSARSA import AgentSARSA
from practica2.agentQ import AgentQ
from practica2.agentMonteCarlo import AgentMonteCarlo
from practica2.agentGenetico import AgentGenetico
from practica2.agentDP import AgentDP
import gymnasium as gym
import time
import numpy as np

def train_and_evaluate(agent_class, name, episodes=10000, max_steps=100, render=False):
    print(f"\n--- {name} ---")
    
    # 1. Configurar Entorno para Entrenamiento
    env = gym.make("FrozenLake-v1", map_name="4x4", is_slippery=True, render_mode=None)
    n_states = env.observation_space.n
    n_actions = env.action_space.n
    
    # 2. Inicializar Agente
    if agent_class == AgentGenetico:
        agent = agent_class(n_states=n_states, n_actions=n_actions, population_size=50, mutation_rate=0.1)
    elif agent_class == AgentDP:
        agent = agent_class(n_states=n_states, n_actions=n_actions)
    else:
        agent = agent_class(alpha=0.1, gamma=0.99, n_states=n_states, n_actions=n_actions)

    # 3. Entrenar Agente
    print(f"Training {name}...")
    start_time = time.time()
    
    if agent_class == AgentGenetico:
        # El Algoritmo Genético usa generaciones
        generations = episodes // 10 
        agent.train(env, generations=generations, episodes_per_eval=5)
    elif agent_class == AgentDP:
        # La Programación Dinámica usa Iteración de Valor (sin episodios)
        agent.train(env)
    else:
        agent.train(env, episodes=episodes, max_steps=max_steps, epsilon_decay=True)
        
    print(f"Training complete in {time.time() - start_time:.2f}s")
    env.close()

    # 4. Evaluar Agente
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

    # 5. Visualizar Agente 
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

def main(
    agent: str = typer.Option("all", help="Agente a ejecutar: sarsa, qlearning, montecarlo, genetico, dp, o all"),
    episodes: int = typer.Option(10000, help="Número de episodios de entrenamiento"),
    render: bool = typer.Option(True, help="Renderizar el agente después del entrenamiento")
):
    """
    Ejecutar agentes de RL en Frozen Lake.
    """
    agents_map = {
        "sarsa": (AgentSARSA, "SARSA"),
        "qlearning": (AgentQ, "Q-Learning"),
        "montecarlo": (AgentMonteCarlo, "Monte Carlo"),
        "genetico": (AgentGenetico, "Algoritmo Genético"),
        "dp": (AgentDP, "Programación Dinámica")
    }

    if agent == "all":
        for name, (cls, label) in agents_map.items():
            # Ajustar episodios para el Algoritmo Genético si se ejecutan todos
            current_episodes = 500 if name == "genetico" and episodes == 10000 else episodes
            train_and_evaluate(cls, label, episodes=current_episodes, render=render)
    elif agent in agents_map:
        cls, label = agents_map[agent]
        train_and_evaluate(cls, label, episodes=episodes, render=render)
    else:
        typer.echo(f"Unknown agent: {agent}")
        raise typer.Exit(code=1)

if __name__ == "__main__":
    typer.run(main)