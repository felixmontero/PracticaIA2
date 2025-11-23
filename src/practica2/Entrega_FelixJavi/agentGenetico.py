import numpy as np
import random
from iaLib import agent

class AgentGenetico(agent.Agent):
    def __init__(self, n_states, n_actions, population_size=50, mutation_rate=0.1, seed=0):
        super().__init__(long_memoria=0)

        self.__n_states = n_states
        self.__n_actions = n_actions
        self.__population_size = population_size
        self.__mutation_rate = mutation_rate
        
        # Población: Lista de políticas (cada política es una lista de acciones para cada estado)
        # Inicializar población aleatoria
        np.random.seed(seed)
        random.seed(seed)
        self.population = [
            np.random.randint(0, n_actions, size=n_states) 
            for _ in range(population_size)
        ]
        
        self.best_policy = None

    def evaluate_fitness(self, policy, env, episodes=10):
        """ Evalúa la aptitud de una política (recompensa promedio + heurística). """
        total_fitness = 0
        
        # Posición objetivo en mapa 4x4 es (3,3) -> estado 15
        goal_row, goal_col = 3, 3
        
        for _ in range(episodes):
            state, _ = env.reset()
            terminated = False
            truncated = False
            
            episode_reward = 0
            
            while not (terminated or truncated):
                action = policy[state]
                state, reward, terminated, truncated, _ = env.step(action)
                episode_reward += reward
            
            # Calcular aptitud para este episodio
            if episode_reward > 0:
                # Alcanzó el objetivo: Alta aptitud
                fitness = 1.0
            else:
                # No alcanzó el objetivo: Aptitud heurística basada en distancia
                # Convertir estado a (fila, col)
                row, col = divmod(state, 4)
                dist = abs(row - goal_row) + abs(col - goal_col)
                max_dist = 6 # De (0,0) a (3,3)
                
                # Pequeña aptitud por acercarse (max 0.1)
                fitness = 0.1 * (1 - (dist / max_dist))
            
            total_fitness += fitness
                
        return total_fitness / episodes

    def select_parents(self, fitness_scores):
        """ Selecciona padres usando selección por torneo. """
        parents = []
        for _ in range(self.__population_size):
            # Tamaño del torneo 3
            candidates_indices = random.sample(range(self.__population_size), 3)
            best_idx = max(candidates_indices, key=lambda idx: fitness_scores[idx])
            parents.append(self.population[best_idx])
        return parents

    def crossover(self, parent1, parent2):
        """ Realiza cruce de un solo punto. """
        point = random.randint(1, self.__n_states - 1)
        child1 = np.concatenate((parent1[:point], parent2[point:]))
        child2 = np.concatenate((parent2[:point], parent1[point:]))
        return child1, child2

    def mutate(self, policy):
        """ Muta la política con una pequeña probabilidad. """
        for i in range(self.__n_states):
            if random.random() < self.__mutation_rate:
                policy[i] = random.randint(0, self.__n_actions - 1)
        return policy

    def train(self, env, generations, episodes_per_eval=5):
        """ Entrena al agente usando un Algoritmo Genético. """
        
        for generation in range(generations):
            # 1. Evaluar Aptitud
            fitness_scores = [
                self.evaluate_fitness(policy, env, episodes_per_eval) 
                for policy in self.population
            ]
            
            # Rastrear mejor política
            best_idx = np.argmax(fitness_scores)
            self.best_policy = self.population[best_idx]
            
            # Opcional: Imprimir progreso
            # if generation % 10 == 0:
            #     print(f"Gen {generation}: Best Fitness = {fitness_scores[best_idx]}")

            # 2. Selección
            parents = self.select_parents(fitness_scores)
            
            # 3. Cruce y Mutación
            next_population = []
            for i in range(0, self.__population_size, 2):
                parent1 = parents[i]
                parent2 = parents[i+1] if i+1 < len(parents) else parents[0]
                
                child1, child2 = self.crossover(parent1, parent2)
                
                next_population.append(self.mutate(child1))
                next_population.append(self.mutate(child2))
            
            self.population = next_population[:self.__population_size]

    def actua(self, estat):
        """ Selecciona una acción usando la mejor política encontrada. """
        if self.best_policy is not None:
            return self.best_policy[estat]
        return np.random.randint(0, self.__n_actions)
