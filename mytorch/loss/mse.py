from mytorch import Tensor

def MeanSquaredError(preds: Tensor, actual: Tensor):

    squared_diff = ((preds - actual)**2.0).sum()
    num_samples = actual.data.shape[0]
    mse_loss = squared_diff * (1 / num_samples)
    return mse_loss