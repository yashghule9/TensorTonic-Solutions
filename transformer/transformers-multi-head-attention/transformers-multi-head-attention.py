import torch

def multi_head_attention(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor,
                         W_q: torch.Tensor, W_k: torch.Tensor, W_v: torch.Tensor,
                         W_o: torch.Tensor, num_heads: int) -> torch.Tensor:
    
    """
    Returns the multi-head attention output with shape (batch, query_length, d_model) and the dtype of Q.
    """
    Query = Q @ W_q
    Key = K @ W_k
    Value = V @W_v
    batch_size = Q.shape[0]
    query_length = Q.shape[1]
    key_length = K.shape[1]
    d_model = Query.shape[-1]
    dk = d_model // num_heads
    Query = Query.reshape(batch_size, query_length, num_heads, dk)
    Key = Key.reshape(batch_size, key_length, num_heads, dk)
    Value = Value.reshape(batch_size, key_length, num_heads, dk)
    Query = Query.transpose(1, 2)
    Key = Key.transpose(1, 2)
    Value = Value.transpose(1, 2)
    scores = Query @ Key.transpose(-2, -1)

    scores = scores / math.sqrt(dk)

    weights = torch.softmax(scores, dim=-1)

    head_output = weights @ Value

    head_output = head_output.transpose(1, 2)
    
    head_output = head_output.reshape(batch_size, query_length, d_model)

    output = head_output @ W_o
    return output.to(dtype=Q.dtype)

    

