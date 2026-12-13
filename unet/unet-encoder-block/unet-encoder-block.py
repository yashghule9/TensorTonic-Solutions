import torch
import torch.nn.functional as F

def unet_encoder_block(x: torch.Tensor, kernel1: torch.Tensor, bias1: torch.Tensor,
                       kernel2: torch.Tensor, bias2: torch.Tensor) -> dict:
    """
    Returns pooled with shape (B, H // 2, W // 2, C2) and skip with shape (B, H, W, C2) in a dictionary, both with the dtype of x.
    """
    x = x.permute(0, 3, 1, 2)

    kernel1 = kernel1.permute(3, 2, 0, 1)
    kernel2 = kernel2.permute(3, 2, 0, 1)

  
    p1 = kernel1.shape[2] // 2
    x = F.relu(F.conv2d(x, kernel1, bias1, padding=p1))

    p2 = kernel2.shape[2] // 2
    x = F.relu(F.conv2d(x, kernel2, bias2, padding=p2))

 
    skip = x


    pooled = F.max_pool2d(x, kernel_size=2, stride=2)


    skip = skip.permute(0, 2, 3, 1)
    pooled = pooled.permute(0, 2, 3, 1)

    return {
        "pooled": pooled,
        "skip": skip
    }

