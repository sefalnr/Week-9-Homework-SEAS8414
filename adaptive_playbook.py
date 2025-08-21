import numpy as np

class AdaptivePlaybook:
    def __init__(self, actions, epsilon=0.1):
        self.actions = actions
        self.epsilon = epsilon
        self.q_values = {a: 0.0 for a in actions}
        self.action_counts = {a: 0 for a in actions}

    def choose_action(self):
        if np.random.rand() < self.epsilon:
            return np.random.choice(self.actions)
        return max(self.q_values, key=self.q_values.get)

    def update_q_value(self, action, reward):
        self.action_counts[action] += 1
        self.q_values[action] += (reward - self.q_values[action]) / self.action_counts[action]
