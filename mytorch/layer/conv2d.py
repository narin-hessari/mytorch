from mytorch import Tensor
from mytorch.layer import Layer

import numpy as np

class Conv2d(Layer):
    
    def __init__(self, in_channels, out_channels, kernel_size=(1, 1), stride=(1, 1), padding=(1, 1), need_bias: bool = False, mode="xavier") -> None:
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.need_bias = need_bias
        self.weight: Tensor = None
        self.bias: Tensor = None
        self.initialize_mode = mode

        self.initialize()

    def forward(self, x: Tensor) -> Tensor:
        "Implement forward pass"
        if len(x.shape) != 4:
            raise ValueError("Input tensor should have shape (batch_size, in_channels, in_height, in_width)")

        batch_size, in_channels, in_height, in_width = x.shape
        out_height = (in_height + 2 * self.padding[0] - self.kernel_size[0]) // self.stride[0] + 1
        out_width = (in_width + 2 * self.padding[1] - self.kernel_size[1]) // self.stride[1] + 1
        
        # Pad the input tensor
        x_padded = np.pad(x.data, ((0, 0), (0, 0), (self.padding[0], self.padding[0]), (self.padding[1], self.padding[1])), mode='constant')
        
        # Initialize output tensor
        output = np.zeros((batch_size, self.out_channels, out_height, out_width))
        
        # Perform convolution
        for h in range(out_height):
            for w in range(out_width):
                h_start = h * self.stride[0]
                h_end = h_start + self.kernel_size[0]
                w_start = w * self.stride[1]
                w_end = w_start + self.kernel_size[1]
                
                window = x_padded[:, :, h_start:h_end, w_start:w_end]
                output[:, :, h, w] = np.sum(window * self.weight.data, axis=(2, 3))
                
                if self.need_bias:
                    output[:, :, h, w] += self.bias.data
        
        return Tensor(output)

    
    def initialize(self):
        self.weight = Tensor(
            data=np.random.randn(self.out_channels, self.in_channels, *self.kernel_size),
            requires_grad=True
        )

        if self.need_bias:
            self.bias = Tensor(
                data=np.zeros((self.out_channels, 1, 1)),
                requires_grad=True
            )

    def zero_grad(self):
        if self.weight is not None:
            self.weight.zero_grad()

        if self.bias is not None:
            self.bias.zero_grad()

    def parameters(self):

        params = [self.weight]
        if self.bias is not None:
            params.append(self.bias)
        return params
    
    def __str__(self) -> str:
        return "conv 2d - total params: {} - kernel: {}, stride: {}, padding: {}".format(
                                                                                    self.kernel_size[0] * self.kernel_size[1],
                                                                                    self.kernel_size,
                                                                                    self.stride, self.padding)
