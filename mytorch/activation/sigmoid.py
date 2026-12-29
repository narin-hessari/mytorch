import numpy as np
from mytorch import Tensor, Dependency

def sigmoid(x: Tensor) -> Tensor:
    """
    Apply the sigmoid activation.
    hint: you can do it using function you've implemented (not directly define grad func)
    """
    # Calculate sigmoid function
    A = Tensor(np.ones_like(x.data))
    B = Tensor(np.ones_like(x.data)) + (-x).exp()
    sigmoid_result = A * (B ** -1)
    
    # Set gradient function if required
    req_grad = x.requires_grad
    if req_grad:
        def grad_fn(grad: np.ndarray):
            grad_sigmoid = sigmoid_result.data * (1 - sigmoid_result.data)
            return grad * grad_sigmoid
        
        depends_on = [Dependency(x, grad_fn)]
    else:
        depends_on = []
    
    return Tensor(
        data=sigmoid_result.data,
        requires_grad=req_grad,
        depends_on=depends_on
    )