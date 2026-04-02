from __future__ import annotations

from dataclasses import dataclass
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import torch
from torch import Tensor, nn


@dataclass
class DINConfig:
    item_vocab_size: int
    dense_feature_dim: int
    embedding_dim: int = 80
    mlp_hidden_dims: tuple[int, ...] = (192, 96, 48)
    dropout: float = 0.1
    padding_idx: int = 0


class AttentionPooling(nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(
        self,
        query_embedding: Tensor,
        history_embeddings: Tensor,
        history_mask: Tensor,
    ) -> Tensor:
        # query_embedding: [batch, embed_dim]
        # history_embeddings: [batch, seq_len, embed_dim]
        # history_mask: [batch, seq_len], True means valid position
        attention_logits = torch.sum(
            history_embeddings * query_embedding.unsqueeze(1),
            dim=-1,
        )
        attention_logits = attention_logits.masked_fill(~history_mask, -1e9)
        attention_weights = torch.softmax(attention_logits, dim=-1)
        attention_weights = attention_weights * history_mask.float()
        normalization = attention_weights.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        attention_weights = attention_weights / normalization
        pooled_embedding = torch.sum(
            history_embeddings * attention_weights.unsqueeze(-1),
            dim=1,
        )
        return pooled_embedding


class DINRanker(nn.Module):
    def __init__(self, config: DINConfig) -> None:
        super().__init__()
        self.config = config
        self.item_embedding = nn.Embedding(
            num_embeddings=config.item_vocab_size,
            embedding_dim=config.embedding_dim,
            padding_idx=config.padding_idx,
        )
        self.attention_pooling = AttentionPooling()

        interaction_dim = config.embedding_dim * 4 + config.dense_feature_dim
        mlp_layers: list[nn.Module] = []
        input_dim = interaction_dim
        for hidden_dim in config.mlp_hidden_dims:
            mlp_layers.append(nn.Linear(input_dim, hidden_dim))
            mlp_layers.append(nn.ReLU())
            mlp_layers.append(nn.Dropout(config.dropout))
            input_dim = hidden_dim
        self.mlp = nn.Sequential(*mlp_layers)
        self.output_layer = nn.Linear(input_dim, 1)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.item_embedding.weight)
        if self.item_embedding.padding_idx is not None:
            with torch.no_grad():
                self.item_embedding.weight[self.item_embedding.padding_idx].fill_(0.0)

        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(
        self,
        item_ids: Tensor,
        history_item_ids: Tensor,
        dense_features: Tensor,
    ) -> Tensor:
        item_embedding = self.item_embedding(item_ids)
        history_embeddings = self.item_embedding(history_item_ids)
        history_mask = history_item_ids.ne(self.config.padding_idx)

        pooled_history = self.attention_pooling(
            query_embedding=item_embedding,
            history_embeddings=history_embeddings,
            history_mask=history_mask,
        )

        interaction_features = torch.cat(
            [
                item_embedding,
                pooled_history,
                item_embedding * pooled_history,
                torch.abs(item_embedding - pooled_history),
                dense_features,
            ],
            dim=-1,
        )
        hidden = self.mlp(interaction_features)
        logits = self.output_layer(hidden).squeeze(-1)
        return logits

    @torch.no_grad()
    def predict_proba(
        self,
        item_ids: Tensor,
        history_item_ids: Tensor,
        dense_features: Tensor,
    ) -> Tensor:
        logits = self.forward(
            item_ids=item_ids,
            history_item_ids=history_item_ids,
            dense_features=dense_features,
        )
        return torch.sigmoid(logits)
