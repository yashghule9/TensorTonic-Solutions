import torch
import torch.nn.functional as F

def unet_output(features: torch.Tensor, W_out: torch.Tensor,
                b_out: torch.Tensor) -> torch.Tensor:
    """
    Returns raw per-pixel class logits with shape (B, H, W, K) in NHWC layout and the dtype of features.
    """
  
    logits = torch.matmul(features, W_out) + b_out

    return logits.to(features.dtype)