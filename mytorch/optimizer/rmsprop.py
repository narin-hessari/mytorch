from mytorch.optimizer import Optimizer
import numpy as np

class RMSprop(Optimizer):
    def __init__(self, layers, learning_rate=0.1, decay_rate=0.99, epsilon=1e-8):
        super().__init__(layers)
        self.learning_rate = learning_rate
        self.decay_rate = decay_rate
        self.epsilon = epsilon
        for l in self.layers:
            # Initialize weights
            l.weight_squared_avg = np.zeros_like(l.weight.data)
            if l.need_bias:
                # Initialize biases
                l.bias_squared_avg = np.zeros_like(l.bias.data)

    def step(self):
        for l in self.layers:
            # Update squared gradient averages for weights
            l.weight_squared_avg = self.decay_rate * l.weight_squared_avg + \
                (1 - self.decay_rate) * l.weight.grad**2
            # Update weights
            l.weight.data -= self.learning_rate * \
                (l.weight.grad / (np.sqrt(l.weight_squared_avg) + self.epsilon))
            if l.need_bias:
                # Update squared gradient averages for biases
                l.bias_squared_avg = self.decay_rate * l.bias_squared_avg + \
                    (1 - self.decay_rate) * l.bias.grad**2
                # Update biases
                l.bias.data -= self.learning_rate * \
                    (l.bias.grad / (np.sqrt(l.bias_squared_avg) + self.epsilon))