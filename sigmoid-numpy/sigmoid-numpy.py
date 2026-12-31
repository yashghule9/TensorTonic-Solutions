import numpy as np

def sigmoid(x: list | float) -> np.ndarray | float:
    """
    Returns the sigmoid value for a scalar or each element of a list.
    """
    x1 = np.array(x)
    ans = 1 / (1+np.exp(-x1))
    return ans

    