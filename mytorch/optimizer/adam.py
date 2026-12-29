from mytorch.optimizer import Optimizer


class Adam(Optimizer):
    def __init__(self, layers, learning_rate=0.001, beta1=0.9, beta2=0.999, epsilon=1e-8):
        super().__init__(layers)
        # Initialize hyperparameters
        self.learning_rate = learning_rate
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        # Initialize momentums and velocities
        self.momentums = {}
        self.velocities = {}
        self.t = 0  # Counter for bias correction
    
    def step(self):
        self.t += 1  # Increment time step
        # Update parameters
        for param, grad in self.model.parameters_and_grads():
            # Initialize momentums and velocities if not present
            if param not in self.momentums:
                self.momentums[param] = 0
            if param not in self.velocities:
                self.velocities[param] = 0
            # Update momentums and velocities with exponential decay
            self.momentums[param] = self.beta1 * self.momentums[param] + (1 - self.beta1) * grad
            self.velocities[param] = self.beta2 * self.velocities[param] + (1 - self.beta2) * grad ** 2
            # Bias correction
            momentum_hat = self.momentums[param] / (1 - self.beta1 ** self.t)
            velocity_hat = self.velocities[param] / (1 - self.beta2 ** self.t)
            # Update parameters using Adam update rule
            param.data -= self.learning_rate * momentum_hat / (velocity_hat ** 0.5 + self.epsilon)