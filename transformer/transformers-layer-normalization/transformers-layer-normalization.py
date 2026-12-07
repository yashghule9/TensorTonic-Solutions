import torch

def layer_norm(x: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    
    
    
    """
    Returns x normalized over the last dimension, then scaled by gamma and shifted by beta, with the shape and dtype of x.
    
    """
    mean = torch.mean(x, dim=-1, keepdim=True)
    var = torch.var(x, dim=-1, correction=0, keepdim=True)
    x_norm = (x - mean) / torch.sqrt(var + eps)
    output = gamma * x_norm + beta
    return output.to(dtype=x.dtype)
  
    

