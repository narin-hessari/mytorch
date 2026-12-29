import numpy as np
from mytorch import Tensor

def flatten(x: Tensor) -> Tensor:
    """
    Flatten the input for a dense layer.
    this methods transforms a n dimensional array into a flat array
    hint: use numpy flatten
    """
    data = x.data.flatten()  # Flatten the data array
    req_grad = x.requires_grad  # Preserve the requires_grad property
    depends_on = x.depends_on  # Preserve the dependencies
    return Tensor(data=data, requires_grad=req_grad, depends_on=depends_on)
