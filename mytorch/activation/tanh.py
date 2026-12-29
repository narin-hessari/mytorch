import numpy as np
from mytorch import Tensor, Dependency

def tanh(x: Tensor) -> Tensor:
    """
    Apply the hyperbolic tangent.
    hint: you can do it using function you've implemented (not directly define grad func)
    """
    # Calculate exponents for terms A and B
    exp_A = x.exp() - (-x).exp()
    exp_B = x.exp() + (-x).exp()
    exp_B_inv = exp_B ** -1
    
    # Calculate tanh function
    tanh_result = exp_A * exp_B_inv
    
    return tanh_result
    # pass