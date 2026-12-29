import numpy as np
from mytorch import Tensor, Dependency

def relu(x: Tensor) -> Tensor:

    # use np.maximum
    data = x.data
    data = np.maximum(data, 0)
    
    req_grad = x.requires_grad
    if req_grad:
        # Gradient function for ReLU
        def grad_fn(grad: np.ndarray):
            return grad * np.where(data > 0, 1, 0)
        depends_on = [Dependency(x, grad_fn)]

    else:
        depends_on = []
        
    return Tensor(data=data, requires_grad=req_grad, depends_on=depends_on)