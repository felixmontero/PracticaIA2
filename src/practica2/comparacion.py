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

def get_env(is_slippery, render_mode=None):
    """Crea el entorno con la configuración especificada."""
    return gym.make("FrozenLake-v1", map_name=MAP_NAME, is_slippery=is_slippery, render_mode=render_mode)

def evaluate_agent(agent, env, n_episodes):
    """Evalúa un agente entrenado y devuelve tasa de éxito y pasos promedio."""
    success_count = 0
    total_steps = 0
    for _ in range(n_episodes):
        state, _ = env.reset()
        terminated = False
        truncated = False
        steps = 0
        while not (terminated or truncated):
            action = agent.actua(state)
            state, reward, terminated, truncated, _ = env.step(action)
            steps += 1
            if terminated and reward == 1.0:
                success_count += 1
        total_steps += steps
    return success_count / n_episodes, total_steps / n_episodes

def generate_conclusions(df):
    """Genera un archivo de texto con las conclusiones del estudio."""
    with open("conclusiones.txt", "w", encoding="utf-8") as f:
        f.write("=== CONCLUSIONES DEL ESTUDIO DE ALGORITMOS RL ===\n\n")
        
        for slippery in [True, False]:
            mode_str = "Resbaladizo (Slippery)" if slippery else "Determinista (Non-Slippery)"
            f.write(f"--- Entorno: {mode_str} ---\n")
            subset = df[df["Slippery"] == slippery]
            
            if subset.empty:
                continue

            best_agent = subset.loc[subset["Tasa Éxito Media"].idxmax()]
            fastest_agent = subset.loc[subset["Tiempo Medio (s)"].idxmin()]
            
            f.write(f"  * Mejor Tasa de Éxito: {best_agent['Algoritmo']} ({best_agent['Tasa Éxito Media']*100:.1f}%)\n")
            f.write(f"  * Agente más Rápido (Entrenamiento): {fastest_agent['Algoritmo']} ({fastest_agent['Tiempo Medio (s)']:.4f}s)\n")
            
            f.write("  * Ranking por Éxito:\n")
            ranking = subset.sort_values(by="Tasa Éxito Media", ascending=False)
            for _, row in ranking.iterrows():
                f.write(f"    - {row['Algoritmo']}: {row['Tasa Éxito Media']*100:.1f}% (Pasos medios: {row['Pasos Medios']:.1f})\n")
            f.write("\n")

def run_experiment():
    print(f"--- Iniciando Comparativa Completa ---")
    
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
    slippery_modes = [True, False]

    # --- BUCLE PRINCIPAL DE COMPARACIÓN ---
    for is_slippery in slippery_modes:
        mode_name = "Slippery" if is_slippery else "Non-Slippery"
        print(f"\n>>> Ejecutando en modo: {mode_name}")
        
        env = get_env(is_slippery)
        n_states = env.observation_space.n
        n_actions = env.action_space.n

        for config in agents_config:
            name = config["name"]
            print(f"  Evaluando: {name}...")
            
            tiempos = []
            exitos = []
            pasos = []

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
                succ, avg_steps = evaluate_agent(agent, env, EVAL_EPISODES)
                exitos.append(succ)
                pasos.append(avg_steps)
                print(f"    Run {i+1}: Tiempo={duration:.2f}s, Éxito={succ*100:.1f}%, Pasos={avg_steps:.1f}")

            # Guardar media de resultados
            results.append({
                "Algoritmo": name,
                "Slippery": is_slippery,
                "Entorno": mode_name,
                "Tiempo Medio (s)": np.mean(tiempos),
                "Tasa Éxito Media": np.mean(exitos),
                "Desv. Éxito": np.std(exitos),
                "Pasos Medios": np.mean(pasos)
            })

    # --- PROCESAMIENTO DE RESULTADOS ---
    df_results = pd.DataFrame(results)
    
    print("\n--- Resultados Finales ---")
    print(df_results)

    # 1. Exportar a Excel
    excel_file = "comparativa_resultados.xlsx"
    df_results.to_excel(excel_file, index=False)
    print(f"\nResultados exportados a '{excel_file}'")

    # 2. Generar Conclusiones
    generate_conclusions(df_results)
    print("Conclusiones generadas en 'conclusiones.txt'")

    # 3. Gráficas
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # Gráfica de Éxito (Agrupada por Slippery)
    sns.barplot(data=df_results, x="Algoritmo", y="Tasa Éxito Media", hue="Entorno", ax=ax1, palette="viridis")
    ax1.set_title("Tasa de Éxito por Entorno")
    ax1.set_ylim(0, 1.05)
    ax1.set_ylabel("Tasa de Éxito (0-1)")

    # Gráfica de Tiempo
    sns.barplot(data=df_results, x="Algoritmo", y="Tiempo Medio (s)", hue="Entorno", ax=ax2, palette="magma")
    ax2.set_title("Tiempo de Entrenamiento")
    ax2.set_ylabel("Segundos")
    
    plt.tight_layout()
    plt.savefig("comparativa_algoritmos.png")
    print("Gráfica guardada como 'comparativa_algoritmos.png'")
    # plt.show() # Commented out to avoid blocking execution in headless environment

    # --- PARTE 2: ESTUDIO DE PARÁMETROS (Q-LEARNING - Solo Slippery) ---
    print("\n--- Iniciando Estudio de Parámetros (Q-Learning - Slippery) ---")
    env = get_env(True) # Usamos slippery para el tuning
    n_states = env.observation_space.n
    n_actions = env.action_space.n
    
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
                succ, _ = evaluate_agent(agent, env, EVAL_EPISODES)
                temp_success.append(succ)
            
            mean_score = np.mean(temp_success)
            param_results[i, j] = mean_score
            print(f"Alpha={alpha}, Gamma={gamma} -> Éxito={mean_score:.2f}")

    # --- GRÁFICA 2: HEATMAP DE PARÁMETROS ---
    plt.figure(figsize=(8, 6))
    sns.heatmap(param_results, annot=True, xticklabels=gammas, yticklabels=alphas, cmap="coolwarm")
    plt.title("Q-Learning: Alpha vs Gamma (Slippery)")
    plt.xlabel("Gamma")
    plt.ylabel("Alpha")
    
    plt.savefig("estudio_parametros.png")
    print("Gráfica de parámetros guardada.")
    # plt.show() # Commented out to avoid blocking execution in headless environment

if __name__ == "__main__":
    run_experiment()