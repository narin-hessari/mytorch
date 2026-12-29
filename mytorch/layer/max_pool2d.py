from mytorch import Tensor
from mytorch.layer import Layer

import numpy as np

class MaxPool2d(Layer):
    def __init__(self, in_channels, out_channels, kernel_size=(1, 1), stride=(1, 1), padding=(1, 1)) -> None:
        super()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, x: Tensor) -> Tensor:
    
        batch_size, in_channels, in_height, in_width = x.shape
        k_height, k_width = self.kernel_size
        stride_height, stride_width = self.stride
        pad_height, pad_width = self.padding
        
        out_height = int((in_height + 2 * pad_height - k_height) / stride_height) + 1
        out_width = int((in_width + 2 * pad_width - k_width) / stride_width) + 1
        
        # Pad the input tensor
        x_padded = np.pad(x.data, ((0, 0), (0, 0), (pad_height, pad_height), (pad_width, pad_width)), mode='constant')
        
        # Initialize output tensor
        output = np.zeros((batch_size, in_channels, out_height, out_width))
        
        # Perform max pooling
        for h in range(out_height):
            for w in range(out_width):
                h_start = h * stride_height
                h_end = h_start + k_height
                w_start = w * stride_width
                w_end = w_start + k_width
                
                window = x_padded[:, :, h_start:h_end, w_start:w_end]
                output[:, :, h, w] = np.max(window, axis=(2, 3))
        
        return Tensor(output)
    
    def __str__(self) -> str:
        return "max pool 2d - kernel: {}, stride: {}, padding: {}".format(self.kernel_size, self.stride, self.padding)
