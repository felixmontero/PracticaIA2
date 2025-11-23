import numpy as np
import random
from iaLib import agent

class AgentSARSA(agent.Agent):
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
        """ Entrena al agente usando el algoritmo SARSA. """
        epsilon = 1.0
        min_epsilon = 0.01
        decay_rate = 0.001

        for episode in range(episodes):
            state, _ = env.reset()
            action = self.epsilon_greedy(state, epsilon)

            for _ in range(max_steps):
                next_state, reward, terminated, truncated, _ = env.step(action)
                next_action = self.epsilon_greedy(next_state, epsilon)

                # Actualización SARSA
                # Q(S, A) <- Q(S, A) + alpha * [R + gamma * Q(S', A') - Q(S, A)]
                target = reward + self.__gamma * self.q[next_state][next_action]
                self.q[state][action] += self.__alpha * (target - self.q[state][action])

                state = next_state
                action = next_action

                if terminated or truncated:
                    break
            
            if epsilon_decay:
                epsilon = max(min_epsilon, epsilon - decay_rate)

    def actua(self, estat):
        """ Selecciona una acción para el estado dado (Greedy). """
        return np.argmax(self.q[estat])
