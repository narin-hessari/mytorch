from mytorch import Tensor
from mytorch.layer import Layer

import numpy as np

class AvgPool2d(Layer):
    def __init__(self, in_channels, out_channels, kernel_size=(1, 1), stride=(1, 1), padding=(1, 1)) -> None:
        super()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, x: Tensor) -> Tensor:
        batch_size, in_height, in_width, in_channels = x.shape

        # Compute output dimensions
        out_height = (in_height - self.kernel_size[0] + 2 * self.padding[0]) // self.stride[0] + 1
        out_width = (in_width - self.kernel_size[1] + 2 * self.padding[1]) // self.stride[1] + 1

        # Initialize output tensor
        out = np.zeros((batch_size, out_height, out_width, self.out_channels))

        # Pad input tensor
        padded_x = np.pad(x.data, ((0, 0), (self.padding[0], self.padding[0]), (self.padding[1], self.padding[1]), (0, 0)), mode='constant')

        # Perform average pooling
        for b in range(batch_size):
            for c_out in range(self.out_channels):
                for i in range(0, in_height, self.stride[0]):
                    for j in range(0, in_width, self.stride[1]):
                        patch = padded_x[b, i:i+self.kernel_size[0], j:j+self.kernel_size[1], :]
                        out[b, i//self.stride[0], j//self.stride[1], c_out] = np.mean(patch[:, :, c_out])

        return Tensor(out)
    
    def __str__(self) -> str:
        return "avg pool 2d - kernel: {}, stride: {}, padding: {}".format(self.kernel_size, self.stride, self.padding)
