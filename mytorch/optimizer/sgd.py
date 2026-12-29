from typing import List
from mytorch.layer import Layer
from mytorch.optimizer import Optimizer

class SGD(Optimizer):
    def __init__(self, layers:List[Layer], learning_rate=0.1):
        super().__init__(layers)
        self.learning_rate = learning_rate

    def step(self):
        # Update parameters using SGD algorithm
        for l in self.layers:
            l.weight = l.weight - (self.learning_rate * l.weight.grad)
            if l.need_bias:
                l.bias = l.bias - (self.learning_rate * l.bias.grad)
