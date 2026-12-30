import torch

def patch_embed(image: torch.Tensor, patch_size: int,
                W_proj: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """
    Returns patch embeddings with shape (B, N, D) and the dtype of image.
    """
    B, H,W,C = image.shape
    P = patch_size
    num_h = H//P
    num_w = W//P

    image = image[:, :num_h*P, :num_w *P, :]
    x = image.reshape(B, num_h, P, num_w,P,C)
    x = x.permute(0, 1, 3, 2, 4, 5)
    x = x.reshape(B, num_h * num_w, P * P * C)


    output = x @ W_proj + bias

    return output.to(dtype=image.dtype)

    
    
    