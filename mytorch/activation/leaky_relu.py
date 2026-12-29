import numpy as np
from mytorch import Tensor, Dependency

def leaky_relu(x: Tensor) -> Tensor:
    """
    Apply the leaky ReLU activation.
    fill 'data' and 'req_grad' and implement LeakyRelu grad_fn
    hint: use np.where like Relu method but for LeakyRelu
    """

    alpha = 0.01  # Leaky coefficient
    data = np.where(x.data > 0, x.data, alpha * x.data)  # Apply Leaky ReLU function
    req_grad = x.requires_grad  # Preserve the requires_grad property of the input tensor

    if req_grad:
        def grad_fn(grad: np.ndarray):
            # Gradient function for Leaky ReLU.
            return np.where(x.data > 0, grad, alpha * grad)

        depends_on = [Dependency(x, grad_fn)]
    else:
        depends_on = []

    return Tensor(data=data, requires_grad=req_grad, depends_on=depends_on)
