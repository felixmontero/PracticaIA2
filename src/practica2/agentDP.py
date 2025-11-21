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
        Trains the agent using Value Iteration.
        Requires env to expose the transition dynamics env.P.
        """
        # Check if env has P (transition probability matrix)
        # Gymnasium FrozenLake exposes it in unwrapped or directly if not wrapped too much
        try:
            P = env.unwrapped.P
        except AttributeError:
            print("Error: Environment does not expose transition model (P). Dynamic Programming cannot be applied.")
            return

        # Value Iteration
        while True:
            delta = 0
            for s in range(self.__n_states):
                v = self.V[s]
                
                # Calculate value for all actions
                action_values = np.zeros(self.__n_actions)
                for a in range(self.__n_actions):
                    for prob, next_state, reward, terminated in P[s][a]:
                        action_values[a] += prob * (reward + self.__gamma * self.V[next_state])
                
                # Update Value Function
                self.V[s] = np.max(action_values)
                
                delta = max(delta, abs(v - self.V[s]))
            
            if delta < self.__theta:
                break
        
        # Extract Policy
        for s in range(self.__n_states):
            action_values = np.zeros(self.__n_actions)
            for a in range(self.__n_actions):
                for prob, next_state, reward, terminated in P[s][a]:
                    action_values[a] += prob * (reward + self.__gamma * self.V[next_state])
            
            self.policy[s] = np.argmax(action_values)

    def actua(self, estat):
        """ Selects an action using the optimal policy found. """
        return self.policy[estat]
