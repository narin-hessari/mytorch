from mytorch.optimizer import Optimizer
import numpy as np

class Momentum(Optimizer):
    def __init__(self, layers, learning_rate=0.1, momentum=0.9):
        super().__init__(layers)
        self.learning_rate = learning_rate
        self.momentum = momentum

        for l in self.layers:
            l.weight_velocity = np.zeros_like(l.weight.data)
            if l.need_bias:
                l.bias_velocity = np.zeros_like(l.bias.data)

    def step(self):
        for l in self.layers:
            # Update weight velocity
            l.weight_velocity = self.momentum * l.weight_velocity - self.learning_rate * l.weight.grad
            # Update weights using velocity
            l.weight.data = l.weight.data + l.weight_velocity

            if l.need_bias:
                # Update bias velocity
                l.bias_velocity = self.momentum * l.bias_velocity - self.learning_rate * l.bias.grad
                # Update biases using velocity
                l.bias.data = l.bias.data + l.bias_velocity