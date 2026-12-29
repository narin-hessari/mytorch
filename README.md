# MyTorch: a Small Deep Learning Library in NumPy

I implemented tensor operations, layers, losses, and optimizers for a NumPy library with reverse-mode automatic differentiation. The repository includes a regression demo, a MyTorch digit classifier, and two PyTorch classifiers for comparison.

## What is implemented

- Tensor operations with gradient tracking
- Linear layers, activations, MSE and cross-entropy losses
- SGD, and first versions of Momentum, RMSprop and Adam
- Forward passes for convolution and pooling

## Results

| Model | Dataset | Test accuracy |
|---|---|---|
| MLP in MyTorch, SGD | MNIST subset (10,000 train / 1,000 test) | 94% |
| MLP in PyTorch | CIFAR-10 | 53% |
| CNN in PyTorch | CIFAR-10 | 76% best, 75% final |

As a check on the gradients, `linear_regression.ipynb` recovers the known coefficients (2, −3, 4) and bias 5 to within 0.01.

## Run

From the repository root, install the dependencies for the data-free demo and open the notebook.

```bash
python -m pip install numpy matplotlib pillow jupyter
python -m jupyter notebook linear_regression.ipynb
```

Run all cells. The demo recovers the three coefficients and bias within 0.01.

- The [MNIST demo](mnist_mlp.ipynb) expects the original course image subset under `MNIST/train` and `MNIST/test`, with the original file naming and label order. Supply the images separately.
- For the [CIFAR-10 MLP](notebooks/cifar10_mlp_pytorch.ipynb) and [CNN](notebooks/cifar10_cnn_pytorch.ipynb), install [requirements.txt](requirements.txt). These notebooks use torchvision to download CIFAR-10 under `data_cifar/`.

The classification scores come from the saved course runs.

## Credits

University coursework, Amirkabir University of Technology. Upstream credit goes to [rs-dl-framework](https://github.com/amirrezarajabi/rs-dl-framework).
