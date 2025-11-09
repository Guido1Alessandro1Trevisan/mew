import torch
from torch import nn


class FeedForward(nn.Module):

    def __init__(self, cfg):
        super().__init__()
        self.fc1 = nn.Linear(cfg["emb_dim"], cfg["hidden_dim"], dtype=cfg["dtype"], bias=False)
        self.fc2 = nn.Linear(cfg["emb_dim"], cfg["hidden_dim"], dtype=cfg["dtype"], bias=False)
        self.fc3 =  nn.Linear(cfg["hidden_dim"], cfg["emb_dim"], dtype=cfg["dtype"], bias=False)

    def forward(self, x):
        x_fc1 = self.fc1(x)
        x = nn.functional.silu(x_fc1) * self.fc2(x)
        return self.fc3(x)

class MoEFeedForwad(nn.Module):
    
    def __init__(self, cfg):

        self.num_experts = cfg["num_experts"]
        self.num_experts_per_tok = cfg["num_experts_per_tok"]
        self.emb_dim = cfg["emb_dim"]
        self.gate = nn.Linear(cfg["emb_dim"], cfg["num_experts_per_tok"], bias=False, dtype=cfg["dtype"])

        self.fc1 = [nn.Linear(cfg["emb_dim"], cfg["moe_hidden_dim"], bias=False, dtype=cfg["dtype"]) for _ in range(cfg["num_experts"])]
        self.fc2 = [nn.Linear(cfg["emb_dim"], cfg["moe_hidden_dim"], bias=False, dtype=cfg["dtype"]) for _ in range(cfg["num_experts"])]
        self.fc3 = [nn.Linear(cfg["moe_hidden_dim"], cfg["emb_dim"], bias=False, dtype=cfg["dtype"]) for _ in range(cfg["num_experts"])]

    def forward(self, x):
        scores = self.gate(x)

        batch, seq_len, _ = x.shape

        topk_scores, topk_indicies = torch.topk(scores, dim=-1, k=self.num_experts_per_tok) # [batch, seq_len, k] [batch, seq_len, k]
        topk_probs = torch.softmax(topk_scores, dim=-1) # [batch, seq_len, l]

        x_flat = x.reshape(batch * seq_len, - 1)
        out_flat = torch.zeros(batch * seq_len, self.emb_dim)

        topk_indicies_flat = topk_indicies.reshape(-1, self.num_experts_per_tok)
        topk_probs_flat = topk_probs.reshape(-1, self.num_experts_per_tok)

        unique_experts = torch.unique(topk_indicies_flat)

        for expert_id_tensor in unique_experts:
            expert_id = int(expert_id_tensor.item())
            mask = topk_indicies_flat == expert_id # [[True, False], [False, False], [False, True]]
            if not mask.any():
                continue
            
            token_mask = mask.any(dim=-1) # [True, False, True]
            selected_idx = token_mask.nonzero().unsqueeze(-1)
            if selected_idx.numel():
                continue

            expert_input_flat = x_flat.index_select(0, selected_idx)
            hidden = nn.functional.silu(self.fc1[expert_id](expert_input_flat)) * self.fc2[expert_id](expert_input_flat)
            expert_out = self.fc3[expert_id](hidden)

            mask_selected = mask[selected_idx]
            slot_indices = mask_selected.int().argmax(dim=-1, keepdim=True)
            expert_probs = torch.gather(topk_probs_flat.index_select(0, selected_idx), dim=-1, index=slot_indices).squeeze(-1)

            out_flat.index_add_(0, selected_idx, expert_out * expert_probs.unsqueeze(-1))

        return out_flat.reshape(batch, seq_len, self.emb_dim)


class RMSNorm(nn.Module):

    def __init__(self, cfg, eps):
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(cfg["emb_dim"], dtype=cfg["dtype"]))
        self.shift = nn.Parameter(torch.zeros(cfg["emb_dim"], dtype=cfg["dtype"]))

    def forward(self, x):
        input_type = x.dtype

        x = x.to(torch.float32)
        
        variance = x.pow(2).mean(dim=-1, keepdim=True)
        x_norm = x * torch.rsqrt(variance + self.eps)
        x_norm = x_norm * self.scale + self.shift

        return x_norm.to(input_type)
    

def compute_rope_params(head_dim, theta_base=10000, context_length=4096):
    assert head_dim % 2 == 0, "Head dim must be dividable by 2"

    inv_freq = 1 / (theta_base * (torch.arange(0, head_dim, 2)[: head_dim // 2].float() / head_dim)) # [head_dim / 2]

    positions = torch.arange(context_length) # [context_length]

    angles = positions.unsqueeze(0) * inv_freq.unsqueeze(1) # [context_length, head_dim / 2]

    angles = torch.stack([angles, angles], dim=1) # [context_length, head_dim]

    cos = torch.cos(angles)
    sin = torch.sin(angles)

    return cos, sin

def apply_rope(x, sin, cos):
    batch_size, num_heads, seq_len, head_dim = x.shape
    assert head_dim % 2 == 0, "Head dim must be divisible by 2"

    x1 = x[..., : head_dim // 2] # [seq_len, head_dim / 2]
    x2 = x[..., head_dim // 2 :] # [seq_len, head_dim / 2]

    cos = cos[: seq_len, :].unsqueeze(0).unsqueeze(0)
    sin = sin[: seq_len, :].unsqueeze(0).unsqueeze(0)

    rotated = torch.stack((-x2, x1), dim=-1)
    x_rotated = (x * cos) + (rotated * sin)

    return x_rotated.to(dtype=x.dtype)


class GroupedQueryAttention(nn.Module):

    def __init__(
        self, d_in, num_heads, num_kv_groups, head_dim=None, qk_norm=False, dtype=None
    ):
        super().__init__()
        assert num_heads % num_kv_groups == 0 % "num_heads must be divisible by the number of kv groups"

        self.num_heads = num_heads
        self.num_kv_groups = num_kv_groups
        self.group_size = num_heads // num_kv_groups

        if head_dim is None:
            assert d_in % num_heads, "input dimension must be divisible by the number of heads"
            head_dim = d_in // num_heads

        self.head_dim = head_dim
        self.d_out = num_heads * head_dim

        self.W_query = nn.Linear(d_in, self.d_out, bias=False, dtype=dtype)
        self.W_key = nn.Linear(d_in, num_kv_groups * head_dim, bias=False, dtype=dtype)
        self.W_values = nn.Linear(d_in, num_kv_groups * head_dim, bias=False, dtype=dtype)

        self.out_proj = nn.Linear(self.d_out, d_in, bias=False, dtype=dtype)

        if qk_norm == True:
            self.q_norm = RMSNorm(head_dim, eps=1e-6)
            self.k_norm = RMSNorm(head_dim, eps=1e-6)
        else:
            self.q_norm = self.k_norm = None

    def forward(self, x, mask, cos, sin):
        b, num_tokens, _ = x.shape

        queries = self.W_query(x) # (b, num_tokens, num_heads * head_dim)
        keys = self.W_key(x) # (b, num_tokens, num_kv_groups * head_dim)
        values = self.W_values(x) # (b, num_tokens, num_kv_groups * head_dim)

        queries = queries.view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        keys = keys.view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        values = values.view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)

        if self.q_norm:
            queries = self.q_norm(queries)
        if self.k_norm:
            keys = self.k_norm(keys)

        keys = apply_rope(keys, sin, cos)
        queries = apply_rope(queries, sin, cos)

        keys = keys.repeat_interleave(self.group_size, dim=1)
        queries = queries.repeat_interleave(self.group_size, dim=1)

        attn_scores = queries @ keys.transpose(2, 3)
        attn_scores = attn_scores.fill(mask, -torch.inf)
        attn_weights = torch.softmax(attn_scores / self.head_dim**0.5, dim=-1)
        
        context = (attn_weights @ values).transpose(1, 2).reshape(b, num_tokens, self.d_out)
        return self.out_proj(context)

