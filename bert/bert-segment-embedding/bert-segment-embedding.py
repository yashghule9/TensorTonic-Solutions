import torch
import torch.nn.functional as F

def bert_embeddings(token_ids: torch.Tensor, segment_ids: torch.Tensor,
                    token_embeddings: torch.Tensor, position_embeddings: torch.Tensor,
                    segment_embeddings: torch.Tensor) -> torch.Tensor:
    """
    Returns the BERT input embeddings with shape (B, S, H) and the dtype of token_embeddings.
    """

    B, S = token_ids.shape

  
    tok_emb = F.embedding(token_ids, token_embeddings)

    
    positions = torch.arange(S, device=token_ids.device)
    pos_emb = F.embedding(positions, position_embeddings)

   
    seg_emb = F.embedding(segment_ids, segment_embeddings)

  
    return (tok_emb + pos_emb + seg_emb).to(token_embeddings.dtype)
