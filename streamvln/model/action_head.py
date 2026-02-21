"""
Action head for StreamVLN.
- Fixed action vocabulary: 4 actions (STOP/↑/←/→)
- Fixed padding index: 4
- Predicts K future actions from LLM KV cache
- Encodes predicted action IDs into LLM-compatible embedding sequence
"""

import torch
import torch.nn as nn
from typing import Tuple

ACTION_VOCAB_SIZE = 4
ACTION_PAD_IDX = 4


def kv_cache_to_memory(
    past_key_values,
    num_heads: int,
    head_dim: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if hasattr(past_key_values, "key_cache"):
        key_states = past_key_values.key_cache[-1]
        value_states = past_key_values.value_cache[-1]
    else:
        key_states = past_key_values[-1][0]
        value_states = past_key_values[-1][1]

    bsz, _, seq_len, _ = key_states.shape
    key_states = key_states.permute(0, 2, 1, 3).reshape(bsz, seq_len, num_heads * head_dim)
    value_states = value_states.permute(0, 2, 1, 3).reshape(bsz, seq_len, num_heads * head_dim)
    return key_states.transpose(0, 1), value_states.transpose(0, 1)


class ActionHead(nn.Module):
    def __init__(
        self,
        llm_hidden_size: int,
        llm_num_kv_heads: int,
        llm_head_dim: int,
        num_future_steps: int = 1,
        action_hidden_size: int = 256,
        num_decoder_layers: int = 1,
        num_heads: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.llm_num_kv_heads = llm_num_kv_heads
        self.llm_head_dim = llm_head_dim
        self.num_future_steps = num_future_steps

        kv_dim = llm_num_kv_heads * llm_head_dim
        self.kv_proj = nn.Linear(kv_dim, llm_hidden_size) if kv_dim != llm_hidden_size else nn.Identity()

        self.action_queries = nn.Parameter(torch.randn(1, num_future_steps, llm_hidden_size) * 0.02)

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=llm_hidden_size,
            nhead=num_heads,
            dim_feedforward=action_hidden_size * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=False,
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_decoder_layers)
        self.out_norm = nn.LayerNorm(llm_hidden_size)

        self.action_recon_proj = nn.Linear(llm_hidden_size, ACTION_VOCAB_SIZE)
        self.action_embedding_table = nn.Embedding(
            ACTION_VOCAB_SIZE + 1, llm_hidden_size, padding_idx=ACTION_PAD_IDX
        )
        self.action_pos_embed = nn.Parameter(torch.zeros(1, num_future_steps, llm_hidden_size))
        self.action_embed_norm = nn.LayerNorm(llm_hidden_size)

        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                # ZeRO partition may expose 1D shards during init; xavier requires >=2D.
                if module.weight is not None and module.weight.dim() >= 2:
                    nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, past_key_values) -> Tuple[torch.Tensor, torch.Tensor]:
        key_states, value_states = kv_cache_to_memory(
            past_key_values,
            num_heads=self.llm_num_kv_heads,
            head_dim=self.llm_head_dim,
        )
        memory = self.kv_proj(value_states).transpose(0, 1)  # (B, S, H)
        bsz = memory.size(0)
        tgt = self.action_queries.expand(bsz, -1, -1)  # (B, K, H)
        hidden = self.decoder(tgt, memory)
        hidden = self.out_norm(hidden)  # (B, K, H)
        logits = self.action_recon_proj(hidden)  # (B, K, 4)
        return hidden, logits

    def select_actions(self, action_logits: torch.Tensor) -> torch.Tensor:
        return torch.argmax(action_logits, dim=-1)  # (B, K)

    def encode_actions(self, action_ids: torch.Tensor) -> torch.Tensor:
        if action_ids.dim() == 1:
            action_ids = action_ids.unsqueeze(1)
        embeds = self.action_embedding_table(action_ids)
        k = embeds.size(1)
        embeds = embeds + self.action_pos_embed[:, :k, :]
        return self.action_embed_norm(embeds)
