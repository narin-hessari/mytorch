import numpy as np

def xavier_initializer(shape):

    fan_in, fan_out = shape[0], shape[1]
    limit = np.sqrt(6 / (fan_in + fan_out))
    return np.random.uniform(-limit, limit, size=shape)

def he_initializer(shape):

    fan_in = shape[0]
    stddev = np.sqrt(2 / fan_in)
    return np.random.normal(0, stddev, size=shape)

def random_normal_initializer(shape, mean=0.0, stddev=0.05):

    return np.random.normal(mean, stddev, size=shape)

def zero_initializer(shape):
    
    return np.zeros(shape, dtype=np.float64)

def one_initializer(shape):
    return np.ones(shape, dtype=np.float64)

def initializer(shape, mode="xavier"):
    if mode == "xavier":
        return xavier_initializer(shape)
    elif mode == "he":
        return he_initializer(shape)
    elif mode == "random_normal":
        return random_normal_initializer(shape)
    elif mode == "zero":
        return zero_initializer(shape)
    elif mode == "one":
        return one_initializer(shape)
    else:
        raise NotImplementedError("Not implemented initializer method")
