import torch
from torch import nn, softmax
import math
from protgen.models.transformer import TransformerBlock


class Transformer_cfg(nn.Module):
    def __init__(
        self,
        vocab_size=23,
        dim_embedding=64,
        num_hidden=256,
        max_seq_len=129,
        dropout=0.1,
        dim_head=16,
        num_blocks=3,
    ):
        # now, the objective is to create a classifier free guidance model, adding the family indetifier to the input
        super().__init__()

        self.embeddings = nn.Embedding(vocab_size, dim_embedding, padding_idx=0)
        self.family_embeddings = nn.Embedding(4, dim_embedding)  # 3 families and null
        pe = torch.zeros(max_seq_len, dim_embedding)
        positional_encoding = torch.arange(0, max_seq_len).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, dim_embedding, 2) * -(math.log(10000.0) / dim_embedding)
        )
        pe[:, 0::2] = torch.sin(positional_encoding * div_term)
        pe[:, 1::2] = torch.cos(positional_encoding * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer("positional_embeddings", pe)

        assert (
            dim_embedding % self.dim_head == 0
        ), "dim_embedding must be divisible by dim_head"

        # Dropouts
        self.emb_dropout = nn.Dropout(dropout)

        self.num_blocks = num_blocks

        self.transformer_blocks = nn.ModuleList(
            [
                TransformerBlock(
                    dim_embedding=dim_embedding,
                    num_hidden=num_hidden,
                    dim_head=dim_head,
                    dropout=dropout,
                )
                for _ in range(self.num_blocks)
            ]
        )

        self.language_model_head = nn.Linear(dim_embedding, vocab_size)

    def forward(self, x, family_ids):
        x = self.embeddings(x)
        # Add positional embeddings
        # Add positional embeddings
        seq_len = x.size(1)
        x = x + self.positional_embeddings[:, :seq_len, :]

        # Add family embeddings
        family_embeds = self.family_embeddings(family_ids)
        x = x + family_embeds.unsqueeze(1)

        # Apply dropout
        x = self.emb_dropout(x)

        for layer in self.transformer_blocks:
            x = layer(x)

        output = self.language_model_head(x)

        return output  # (batch of proteins, max_seq_len, vocab_size)
