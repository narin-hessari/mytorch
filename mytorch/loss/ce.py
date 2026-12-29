from mytorch import Tensor

# def CategoricalCrossEntropy(preds: Tensor, label: Tensor):

#     ce_loss = ((label * (preds.log())) + (1 - label) * ((1 - preds).log())).sum()

#     return ce_loss

def CategoricalCrossEntropy(preds: Tensor, label: Tensor):

    loss = - (label * preds.log())
    ce_loss = loss.sum()

    return ce_loss
