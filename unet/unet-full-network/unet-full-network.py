import torch
import torch.nn.functional as F


def unet_forward(x: torch.Tensor, weights: dict) -> torch.Tensor:
    """
    Returns raw per-pixel segmentation logits in NHWC layout with shape (B, H, W, K) and the dtype of x.
    
    """
    def conv(x, kernel_name, bias_name):
        kernel = weights[kernel_name]
        bias = weights[bias_name]

        x = x.permute(0, 3, 1, 2)
        kernel = kernel.permute(3, 2, 0, 1)

        padding = kernel.shape[-1] // 2
        x = F.conv2d(x, kernel, bias, padding=padding)

        x = x.permute(0, 2, 3, 1)

        return F.relu(x)

    s = conv(x, "enc_kernel1", "enc_bias1")
    s = conv(s, "enc_kernel2", "enc_bias2")

    skip = s

    s = F.max_pool2d(
        s.permute(0, 3, 1, 2),
        kernel_size=2,
        stride=2
    ).permute(0, 2, 3, 1)

    m = conv(s, "bridge_kernel1", "bridge_bias1")
    m = conv(m, "bridge_kernel2", "bridge_bias2")

    u = m.repeat_interleave(2, dim=1)
    u = u.repeat_interleave(2, dim=2)

    u = torch.matmul(u, weights["W_up"]) + weights["b_up"]
    u = F.relu(u)

    combined = torch.cat([skip, u], dim=-1)

    d = conv(combined, "dec_kernel1", "dec_bias1")
    d = conv(d, "dec_kernel2", "dec_bias2")

    output = torch.matmul(d, weights["W_out"]) + weights["b_out"]

    return output
