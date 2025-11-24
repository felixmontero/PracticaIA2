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
    ]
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
def plot_learning_curves(env):
    print("\n--- Generando Curvas de Aprendizaje ---")
    
    n_episodes = 2000
    window_size = 100 
    
    agents = [
        ("Q-Learning", AgentQ(n_states=env.observation_space.n, n_actions=env.action_space.n, alpha=0.1, gamma=0.99)),
        ("SARSA", AgentSARSA(n_states=env.observation_space.n, n_actions=env.action_space.n, alpha=0.1, gamma=0.99)),
        ("Monte Carlo", AgentMonteCarlo(n_states=env.observation_space.n, n_actions=env.action_space.n, alpha=0.1, gamma=0.99))
    ]
    
    plt.figure(figsize=(10, 6))
    
    for name, agent in agents:
        print(f"Entrenando {name} para curva de aprendizaje...")
        history = agent.train(env, episodes=n_episodes, max_steps=100, epsilon_decay=True)
        moving_avg = pd.Series(history).rolling(window=window_size).mean()
        plt.plot(moving_avg, label=name)

    plt.title(f"Curva de Aprendizaje (Media Móvil ventana={window_size})")
    plt.xlabel("Episodios")
    plt.ylabel("Recompensa Promedio")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("curva_aprendizaje_rl.png")
    plt.close()
    print("Gráfica guardada: curva_aprendizaje_rl.png")

    print("Entrenando Genético para curva de evolución...")
    generations = 200
    agent_gen = AgentGenetico(n_states=env.observation_space.n, n_actions=env.action_space.n, population_size=50, mutation_rate=0.1)
    history_gen = agent_gen.train(env, generations=generations)
    
    plt.figure(figsize=(10, 6))
    plt.plot(history_gen, color='purple', label='Genético (Best Fitness)')
    plt.title("Evolución del Fitness - Algoritmo Genético")
    plt.xlabel("Generaciones")
    plt.ylabel("Fitness")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("curva_aprendizaje_genetico.png")
    plt.close()
    print("Gráfica guardada: curva_aprendizaje_genetico.png")
    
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
                    # AgentQ, AgentSARSA, AgentMonteCarlo: (alpha, gamma, n_states, n_actions, seed)
                    # params tiene alpha y gamma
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

    # --- PARTE 2: ESTUDIO DE PARÁMETROS (TODOS LOS ALGORITMOS) ---
    print("\n--- Iniciando Estudio de Parámetros Completo ---")
    env = get_env(True) # Usamos slippery para el tuning
    n_states = env.observation_space.n
    n_actions = env.action_space.n
    
    # Definición de estudios
    studies = [
        {
            "name": "Q-Learning",
            "class": AgentQ,
            "params": {"alpha": [0.1, 0.5, 0.9], "gamma": [0.8, 0.9, 0.99]},
            "x_label": "Gamma", "y_label": "Alpha",
            "x_key": "gamma", "y_key": "alpha"
        },
        {
            "name": "SARSA",
            "class": AgentSARSA,
            "params": {"alpha": [0.1, 0.5, 0.9], "gamma": [0.8, 0.9, 0.99]},
            "x_label": "Gamma", "y_label": "Alpha",
            "x_key": "gamma", "y_key": "alpha"
        },
        {
            "name": "Monte Carlo",
            "class": AgentMonteCarlo,
            "params": {"alpha": [0.1, 0.5, 0.9], "gamma": [0.8, 0.9, 0.99]},
            "x_label": "Gamma", "y_label": "Alpha",
            "x_key": "gamma", "y_key": "alpha"
        },
        {
            "name": "Genetic Algorithm",
            "class": AgentGenetico,
            "params": {"population_size": [20, 50, 100], "mutation_rate": [0.01, 0.1, 0.3]},
            "x_label": "Mutation Rate", "y_label": "Population Size",
            "x_key": "mutation_rate", "y_key": "population_size"
        }
    ]

    for study in studies:
        print(f"\nEstudiando: {study['name']}...")
        x_values = study["params"][study["x_key"]]
        y_values = study["params"][study["y_key"]]
        results_matrix = np.zeros((len(y_values), len(x_values)))
        
        for i, y_val in enumerate(y_values):
            for j, x_val in enumerate(x_values):
                # Configurar argumentos
                kwargs = {study["y_key"]: y_val, study["x_key"]: x_val}
                if study["name"] != "Genetic Algorithm":
                    # RL Agents: alpha, gamma, n_states, n_actions
                    kwargs["n_states"] = n_states
                    kwargs["n_actions"] = n_actions
                    # Note: AgentQ/SARSA/MC take alpha/gamma as positional or kwargs. 
                    # We pass them as kwargs which is fine if we don't pass positional args for them.
                else:
                    # Genético tiene constructor diferente
                    kwargs = {"n_states": n_states, "n_actions": n_actions, 
                              "population_size": y_val, "mutation_rate": x_val}

                # Promediar 3 runs
                temp_success = []
                for run in range(3):
                    if study["name"] == "Genetic Algorithm":
                        agent = study["class"](**kwargs, seed=run)
                        agent.train(env, generations=100) # Menos gens para el estudio
                    else:
                        agent = study["class"](**kwargs, seed=run)
                        agent.train(env, episodes=TRAIN_EPISODES, max_steps=100, epsilon_decay=True)
                    
                    succ, _ = evaluate_agent(agent, env, EVAL_EPISODES)
                    temp_success.append(succ)
                
                mean_score = np.mean(temp_success)
                results_matrix[i, j] = mean_score
                print(f"  {study['y_label']}={y_val}, {study['x_label']}={x_val} -> Éxito={mean_score:.2f}")

        # Heatmap
        plt.figure(figsize=(8, 6))
        sns.heatmap(results_matrix, annot=True, xticklabels=x_values, yticklabels=y_values, cmap="coolwarm", vmin=0, vmax=1)
        plt.title(f"{study['name']}: {study['y_label']} vs {study['x_label']}")
        plt.xlabel(study['x_label'])
        plt.ylabel(study['y_label'])
        
        filename = f"estudio_parametros_{study['name'].lower().replace(' ', '_')}.png"
        plt.savefig(filename)
        print(f"Gráfica guardada: {filename}")
        plt.close()

    # --- PARTE 3: VISUALIZACIÓN DE POLÍTICAS ---
    print("\n--- Generando Visualización de Políticas ---")
    
    def plot_policy(agent, env, name):
        policy_grid = np.zeros((4, 4))
        # 0: Left, 1: Down, 2: Right, 3: Up
        arrows = {0: '←', 1: '↓', 2: '→', 3: '↑'}
        
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.set_xlim(0, 4)
        ax.set_ylim(0, 4)
        ax.set_xticks(np.arange(0, 5, 1))
        ax.set_yticks(np.arange(0, 5, 1))
        ax.grid(True)
        ax.invert_yaxis() # Coordenadas de matriz
        
        for s in range(env.observation_space.n):
            row, col = divmod(s, 4)
            action = agent.actua(s)
            
            # Colorear si es agujero o meta
            # Mapa 4x4 default:
            # SFFF
            # FHFH
            # FFFH
            # HFFG
            desc = env.unwrapped.desc
            char = desc[row, col].decode('utf-8')
            
            if char == 'H':
                ax.add_patch(plt.Rectangle((col, row), 1, 1, color='black', alpha=0.3))
            elif char == 'G':
                ax.add_patch(plt.Rectangle((col, row), 1, 1, color='green', alpha=0.3))
            elif char == 'S':
                ax.add_patch(plt.Rectangle((col, row), 1, 1, color='yellow', alpha=0.3))
                
            if char not in ['H', 'G']:
                ax.text(col + 0.5, row + 0.5, arrows[action], 
                        horizontalalignment='center', verticalalignment='center', fontsize=20)
        
        plt.title(f"Política Final: {name}")
        plt.savefig(f"politica_{name.lower().replace(' ', '_')}.png")
        plt.close()

    # Entrenar mejores agentes y plotear
    best_configs = [
        {"name": "Q-Learning", "class": AgentQ, "kwargs": {"alpha": 0.1, "gamma": 0.99}},
        {"name": "SARSA", "class": AgentSARSA, "kwargs": {"alpha": 0.1, "gamma": 0.99}},
        {"name": "Genetic Algorithm", "class": AgentGenetico, "kwargs": {"population_size": 50, "mutation_rate": 0.1}},
    ]
    
    for config in best_configs:
        print(f"Generando política para {config['name']}...")
        if config["name"] == "Genetic Algorithm":
             agent = config["class"](n_states, n_actions, **config["kwargs"], seed=42)
             agent.train(env, generations=200)
        else:
             # Fix: Pass arguments as kwargs only to avoid positional mismatch
             agent = config["class"](n_states=n_states, n_actions=n_actions, seed=42, **config["kwargs"])
             agent.train(env, episodes=2000, max_steps=100)
        
        plot_policy(agent, env, config["name"])

        plot_learning_curves(env)

if __name__ == "__main__":
    run_experiment()