import gymnasium as gym
import numpy as np
import time
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from practica2.agentQ import AgentQ
from practica2.agentSARSA import AgentSARSA
from practica2.agentMonteCarlo import AgentMonteCarlo
from practica2.agentGenetico import AgentGenetico
from practica2.agentDP import AgentDP

# Configuración Global
MAP_NAME = "4x4"
IS_SLIPPERY = True  # Requisito obligatorio [cite: 53]
TRAIN_EPISODES = 2000  # Episodios de entrenamiento
EVAL_EPISODES = 100    # Episodios de evaluación (para promediar) 
N_RUNS = 5             # Repeticiones completas para reducir el ruido estocástico

def get_env(render_mode=None):
    """Crea el entorno con la configuración obligatoria."""
    return gym.make("FrozenLake-v1", map_name=MAP_NAME, is_slippery=IS_SLIPPERY, render_mode=render_mode)

def evaluate_agent(agent, env, n_episodes):
    """Evalúa un agente entrenado y devuelve la tasa de éxito."""
    success_count = 0
    for _ in range(n_episodes):
        state, _ = env.reset()
        terminated = False
        truncated = False
        while not (terminated or truncated):
            action = agent.actua(state)
            state, reward, terminated, truncated, _ = env.step(action)
            if terminated and reward == 1.0:
                success_count += 1
    return success_count / n_episodes

def run_experiment():
    print(f"--- Iniciando Comparativa (Slippery={IS_SLIPPERY}) ---")
    
    # 1. Definición de Agentes a comparar
    # Usaremos parámetros estándar para la comparativa general
    agents_config = [
        {"name": "Q-Learning", "class": AgentQ, "kwargs": {"alpha": 0.1, "gamma": 0.99}},
        {"name": "SARSA", "class": AgentSARSA, "kwargs": {"alpha": 0.1, "gamma": 0.99}},
        {"name": "Monte Carlo", "class": AgentMonteCarlo, "kwargs": {"alpha": 0.1, "gamma": 0.99}},
        {"name": "Genético", "class": AgentGenetico, "kwargs": {"population_size": 50, "mutation_rate": 0.1}},
        {"name": "Prog. Dinámica", "class": AgentDP, "kwargs": {}} 
    ]

    results = []

    env = get_env()
    n_states = env.observation_space.n
    n_actions = env.action_space.n

    # --- BUCLE PRINCIPAL DE COMPARACIÓN ---
    for config in agents_config:
        name = config["name"]
        print(f"\nEvaluando: {name}...")
        
        tiempos = []
        exitos = []

        # Ejecutamos N veces para tener estadística robusta 
        for i in range(N_RUNS):
            # Instanciar agente
            params = config["kwargs"].copy()
            
            # Manejo de argumentos específicos por constructor
            if config["class"] == AgentGenetico:
                agent = config["class"](n_states, n_actions, **params, seed=i)
            elif config["class"] == AgentDP:
                agent = config["class"](n_states, n_actions, **params)
            else:
                agent = config["class"](n_states=n_states, n_actions=n_actions, seed=i, **params)

            # Entrenar
            start_time = time.time()
            if config["class"] == AgentGenetico:
                agent.train(env, generations=200) # Ajuste para genético
            elif config["class"] == AgentDP:
                agent.train(env)
            else:
                agent.train(env, episodes=TRAIN_EPISODES, max_steps=100, epsilon_decay=True)
            
            duration = time.time() - start_time
            tiempos.append(duration)

            # Evaluar
            success_rate = evaluate_agent(agent, env, EVAL_EPISODES)
            exitos.append(success_rate)
            print(f"  Run {i+1}: Tiempo={duration:.2f}s, Éxito={success_rate*100:.1f}%")

        # Guardar media de resultados
        results.append({
            "Algoritmo": name,
            "Tiempo Medio (s)": np.mean(tiempos),
            "Tasa Éxito Media": np.mean(exitos),
            "Desv. Éxito": np.std(exitos)
        })

    # Convertir a DataFrame para visualizar fácil
    df_results = pd.DataFrame(results)
    print("\n--- Resultados Finales ---")
    print(df_results)

    # --- GRÁFICAS 1: COMPARATIVA GENERAL ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # Gráfica de Éxito
    ax1.bar(df_results["Algoritmo"], df_results["Tasa Éxito Media"], yerr=df_results["Desv. Éxito"], capsize=5, color=sns.color_palette("viridis", len(df_results)))
    ax1.set_title("Tasa de Éxito (Promedio de 5 ejecuciones)")
    ax1.set_ylim(0, 1.0)
    ax1.set_ylabel("Tasa de Éxito (0-1)")

    # Gráfica de Tiempo
    sns.barplot(data=df_results, x="Algoritmo", y="Tiempo Medio (s)", ax=ax2, palette="magma")
    ax2.set_title("Tiempo de Entrenamiento")
    ax2.set_ylabel("Segundos")
    
    plt.tight_layout()
    plt.savefig("comparativa_algoritmos.png")
    print("Gráfica guardada como 'comparativa_algoritmos.png'")
    # plt.show() # Commented out to avoid blocking execution in headless environment

    # --- PARTE 2: ESTUDIO DE PARÁMETROS (Q-LEARNING)  ---
    print("\n--- Iniciando Estudio de Parámetros (Q-Learning) ---")
    
    alphas = [0.1, 0.5, 0.9]
    gammas = [0.8, 0.9, 0.99]
    param_results = np.zeros((len(alphas), len(gammas)))

    for i, alpha in enumerate(alphas):
        for j, gamma in enumerate(gammas):
            # Promediamos 3 runs para rapidez
            temp_success = []
            for run in range(3):
                agent = AgentQ(alpha=alpha, gamma=gamma, n_states=n_states, n_actions=n_actions, seed=run)
                agent.train(env, episodes=TRAIN_EPISODES, max_steps=100, epsilon_decay=True)
                temp_success.append(evaluate_agent(agent, env, EVAL_EPISODES))
            
            mean_score = np.mean(temp_success)
            param_results[i, j] = mean_score
            print(f"Alpha={alpha}, Gamma={gamma} -> Éxito={mean_score:.2f}")

    # --- GRÁFICA 2: HEATMAP DE PARÁMETROS ---
    plt.figure(figsize=(8, 6))
    sns.heatmap(param_results, annot=True, xticklabels=gammas, yticklabels=alphas, cmap="coolwarm")
    plt.title("Efecto de Alpha y Gamma en Q-Learning (Tasa de Éxito)")
    plt.xlabel("Gamma (Factor de Descuento)")
    plt.ylabel("Alpha (Tasa de Aprendizaje)")
    
    plt.savefig("estudio_parametros.png")
    print("Gráfica guardada como 'estudio_parametros.png'")
    # plt.show() # Commented out to avoid blocking execution in headless environment

if __name__ == "__main__":
    run_experiment()