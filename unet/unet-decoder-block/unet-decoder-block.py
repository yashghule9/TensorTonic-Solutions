import torch
import torch.nn.functional as F

def unet_decoder_block(x: torch.Tensor, skip: torch.Tensor,
                       W_up: torch.Tensor, b_up: torch.Tensor,
                       kernel1: torch.Tensor, bias1: torch.Tensor,
                       kernel2: torch.Tensor, bias2: torch.Tensor) -> torch.Tensor:
    """
    Returns the decoder features in NHWC layout with shape (B, 2H, 2W, C_out) and the dtype of x.
    """

    x = x.repeat_interleave(2, dim=1)
    x = x.repeat_interleave(2, dim=2)


    x = torch.relu(torch.matmul(x, W_up) + b_up)


    H, W = x.shape[1:3]
    Hs, Ws = skip.shape[1:3]

    r0 = (Hs - H) // 2
    c0 = (Ws - W) // 2

    skip = skip[:, r0:r0 + H, c0:c0 + W, :]


    x = torch.cat([skip, x], dim=-1)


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

