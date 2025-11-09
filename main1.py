
import torch
from torch import nn


def apply_rope(x, sin, cos):
    pass


class RMSNorm(nn.Module):

    def __init__(self, emb_dim, eps, device):

        self.eps = eps
        self.scale = nn.Parameter(emb_dim, device=device, dtype=torch.float32)
        self.emb_dim = emb_dim

    def forward(self, x):
        assert x.shape[-1] == self.emb_dim, "X features must be divisible by embed size"
        t, dtype = x.float(), x.dtype
        t = t * torch.rsqrt(torch.mean(t**2, dim=-1, keepdim=True) + self.eps)
        return (t * self.scale).to(dtype)


class GroupedQueryAttention(nn.Module):

    def __init__(self, emb_dim, num_heads, num_kv_groups, kq_norm, dtype):

        self.emb_dim = emb_dim
        self.num_heads = num_heads
        assert emb_dim % num_heads == 0, "Embedding dimension has to be divisible by number of heads"
        self.head_dim = emb_dim // num_heads
        assert num_heads % num_kv_groups == 0, "Num of heads has to be divisible by kv groups"
        self.group_size = num_heads // num_kv_groups
        self.num_kv_groups = num_kv_groups

        self.d_out = self.head_dim * num_heads

        self.W_keys = nn.Linear(emb_dim, self.d_out, bias=False, dtype=dtype)
        self.W_queries = nn.Linear(emb_dim, num_kv_groups * self.head_dim, bias=False, dtype=dtype)
        self.W_values = nn.Linear(emb_dim, num_kv_groups * self.head_dim, bias=False, dtype=dtype)

        if kq_norm:
            self.k_norm = RMSNorm(emb_dim, 1e-6)
            self.q_norm = RMSNorm(emb_dim, 1e-6)
        else:
            self.k_norm =self.q_norm = None

        self.proj_out = nn.Linear(self.d_out, emb_dim)
        

    def forward(self, x, mask, sin, cos):

        batch, seq_len, _ = x.shape

        keys = self.W_keys(x).reshape(batch, seq_len, self.num_heads, self.head_dim)
        queries = self.W_queries(x).reshape(batch, seq_len, self.num_kv_groups, self.head_dim)
        values = self.W_values(x).reshape(batch, seq_len, self.num_kv_groups, self.head_dim)

        if self.k_norm:
            keys = self.k_norm(keys)
        if self.q_norm:
            queries = self.q_norm(queries)

        keys = apply_rope(keys, sin, cos)
        queries = apply_rope(queries, sin, cos)

        queries = queries.repeat_interleave(self.group_size, dim=-2) # That is the correct attention
        values = values.repeat_interleave(self.group_size, dim=-2) # That is the correct attention
        
        attn_scores = torch.einsum("bhqd,bhkd->bhqk", queries, keys)
        attn_weights = torch.softmax(attn_scores.masked_fill(mask, -torch.inf) / self.head_dim**0.5, dim=-1)
        context = torch.einsum("bhqk,bhkv->bhqv", attn_weights, values).reshape(batch, seq_len, self.d_out)

        return self.proj_out(context)


