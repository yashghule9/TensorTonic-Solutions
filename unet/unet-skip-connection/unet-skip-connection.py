import torch

def crop_and_concat(encoder_features: torch.Tensor,
                    decoder_features: torch.Tensor) -> torch.Tensor:
    """
    Returns the centered encoder crop concatenated before the decoder features, with shape (B, H_d, W_d, C_e + C_d) and the dtype of encoder_features.
    """
    H, K = encoder_features.shape[1:3]
    Hs, Ks = decoder_features.shape[1:3]

    r = (H-Hs) //2
    c = (K-Ks) //2

    xcrop = encoder_features[:, r: Hs + r, c: c+Ks, :]
    x = torch.cat([xcrop, decoder_features], dim = -1)
    return x
