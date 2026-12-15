import torch
import torch.nn.functional as F

def unet_bottleneck(x: torch.Tensor, kernel1: torch.Tensor, bias1: torch.Tensor,
                    kernel2: torch.Tensor, bias2: torch.Tensor) -> torch.Tensor:
    """
    Returns the bottleneck features with shape (B, H, W, C_out) and the dtype of x.
    """
  
    x = x.permute(0, 3, 1, 2)

    
    kernel1 = kernel1.permute(3, 2, 0, 1)
    kernel2 = kernel2.permute(3, 2, 0, 1)

   
    p1 = kernel1.shape[2] // 2
    x = F.relu(
        F.conv2d(x, kernel1, bias1, padding=p1)
    )


    p2 = kernel2.shape[2] // 2
    x = F.relu(
        F.conv2d(x, kernel2, bias2, padding=p2)
    )


    x = x.permute(0, 2, 3, 1)

    return x
