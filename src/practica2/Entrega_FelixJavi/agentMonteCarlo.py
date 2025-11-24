import numpy as np
import random
from iaLib import agent

class AgentMonteCarlo(agent.Agent):
    def __init__(self, alpha, gamma, n_states, n_actions, seed=0):
        super().__init__(long_memoria=0)

        self.__alpha = alpha
        self.__gamma = gamma
        self.__n_states = n_states
        self.__n_actions = n_actions
        
        # Inicializar tabla Q con ceros
        self.q = np.zeros((n_states, n_actions))

        np.random.seed(seed)
        random.seed(seed)

    def epsilon_greedy(self, state, eps):
        """ Selecciona una acción usando la política epsilon-greedy. """
        if random.random() < eps:
            return random.randint(0, self.__n_actions - 1)
        else:
            return np.argmax(self.q[state])

    def train(self, env, episodes, max_steps, epsilon_decay=False):
        epsilon = 1.0
        min_epsilon = 0.01
        decay_rate = 0.001
        rewards_history = []
        
        self.q = np.zeros((self.__n_states, self.__n_actions))
        for episode in range(episodes):
            state, _ = env.reset()
            episode_data = []
            total_reward = 0
            
            # Generar un episodio
            for _ in range(max_steps):
                action = self.epsilon_greedy(state, epsilon)
                next_state, reward, terminated, truncated, _ = env.step(action)
                
                episode_data.append((state, action, reward))
                
                state = next_state
                total_reward += reward

                if terminated or truncated:
                    break
            
            rewards_history.append(total_reward)

            # Actualizar valores Q
            G = 0
            visited_state_actions = set()
            
             # Iterar hacia atrás
            for i in range(len(episode_data) - 1, -1, -1):
                state, action, reward = episode_data[i]
                G = self.__gamma * G + reward
                # Verificación de Primera Visita
                if (state, action) not in visited_state_actions:
                    visited_state_actions.add((state, action))

                    # Regla de actualización: Q(S, A) <- Q(S, A) + alpha * (G - Q(S, A))
                    self.q[state][action] += self.__alpha * (G - self.q[state][action])

            if epsilon_decay:
                epsilon = max(min_epsilon, epsilon - decay_rate)
        
        return rewards_history

    def actua(self, estat):
        """ Selecciona una acción para el estado dado (Greedy). """
        return np.argmax(self.q[estat])
