import numpy as np
from iaLib import agent

class AgentDP(agent.Agent):
    def __init__(self, n_states, n_actions, gamma=0.99, theta=1e-9):
        super().__init__(long_memoria=0)
        self.__n_states = n_states
        self.__n_actions = n_actions
        self.__gamma = gamma
        self.__theta = theta
        self.policy = np.zeros(n_states, dtype=int)
        self.V = np.zeros(n_states)

    def train(self, env):
        """
        Entrena al agente usando Iteración de Valor.
        Requiere que env exponga la dinámica de transición env.P.
        """
        # Verificar si env tiene P (matriz de probabilidad de transición)
        # Gymnasium FrozenLake lo expone en unwrapped o directamente si no está muy envuelto
        try:
            P = env.unwrapped.P
        except AttributeError:
            print("Error: Environment does not expose transition model (P). Dynamic Programming cannot be applied.")
            return

        # Iteración de Valor
        while True:
            delta = 0
            for s in range(self.__n_states):
                v = self.V[s]
                
                # Calcular valor para todas las acciones
                action_values = np.zeros(self.__n_actions)
                for a in range(self.__n_actions):
                    for prob, next_state, reward, terminated in P[s][a]:
                        action_values[a] += prob * (reward + self.__gamma * self.V[next_state])
                
                # Actualizar Función de Valor
                self.V[s] = np.max(action_values)
                
                delta = max(delta, abs(v - self.V[s]))
            
            if delta < self.__theta:
                break
        
        # Extraer Política
        for s in range(self.__n_states):
            action_values = np.zeros(self.__n_actions)
            for a in range(self.__n_actions):
                for prob, next_state, reward, terminated in P[s][a]:
                    action_values[a] += prob * (reward + self.__gamma * self.V[next_state])
            
            self.policy[s] = np.argmax(action_values)

    def actua(self, estat):
        """ Selecciona una acción usando la política óptima encontrada. """
        return self.policy[estat]
