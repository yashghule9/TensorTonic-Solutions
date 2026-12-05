import torch
import math
def positional_encoding(seq_length: int, d_model: int) -> torch.Tensor:
    """
    Returns the sinusoidal position matrix as a tensor with shape (seq_length, d_model) and dtype float32 or float64.
    """
    positions = torch.arange(seq_length, dtype=torch.float32).unsqueeze(1)
    dimensions = torch.arange(0,d_model,2, dtype=torch.float32)
    div_term = torch.exp(dimensions * (-math.log(10000.0) / d_model))
    pe = torch.zeros(seq_length,d_model)
    pe[:,0::2] = torch.sin(positions*div_term)
    pe[:,1::2] = torch.cos(positions*div_term)

    return pe
