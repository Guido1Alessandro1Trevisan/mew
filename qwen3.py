
import torch

from torch import nn

class FeedForward(nn.Module):

    def __init__(self, cfg):
        super().__init__()

        self.fc1 = nn.Linear(cfg["emb_dim"], cfg["hidden_dim"], dtype=cfg["dtpy"], bias=False)
        self.fc2 = nn.Linear(cfg["emb_dim"], cfg["hidden_dim"], dtype=cfg["dtpy"], bias=False)
        self.fc3 = nn.Linear(cfg["hidden_dim"], cfg["emb_dim"], dtype=cfg["dtpy"], bias=False)

    def forward(self, x):

        x_fc1 = self.fc1(x)
        x = nn.functional.silu(x_fc1) * self.fc2(x)
        return self.fc3(x)



class RMSNorm(nn.Module):

    def __init__(self, emb_dim, eps=1e-6, dtype=torch.float32):
        super().__init__()
        self.eps = eps
        self.shift = nn.Parameter(torch.zeros(emb_dim, dtype=dtype))
        self.scale = nn.Parameter(torch.ones(emb_dim, dtype=dtype))

    def forward(self, x):
        input_dtype = x.dtype

        variance = x.pow(2).mean(dim=-1)
        x_norm = variance + self.eps
        x = x * torch.rsqrt(x_norm) * self.scale + self.shift

        return x.to(dtype=input_dtype)


def compute_rope(head_dim, theta_base, context_length):

    inv_freq = 1 / (theta_base ** (torch.arange(0, head_dim, 2).float() / head_dim))

    positions = torch.arange(context_length, dtype=torch.float32)

    angles = positions.unsqueeze(1) * inv_freq.unsqueeze(0)
    angles = torch.cat([angles, angles], dim=-1)

    sin = torch.cos(angles)
    cos = torch.sin(angles)

    return sin, cos
    

def apply_rope(x, sin, cos):

    batch, num_heads, seq_len, head_dim = x.shape

    x1 = x[..., : head_dim // 2]
    x2 = x[..., head_dim // 2 :]

    sin = sin[:seq_len, :].unsqueeze(0).unsqueeze(0)
    cos = cos[:seq_len, :].unsqueeze(0).unsqueeze(0)

    rotated = torch.cat([-x2, x1], dim=-1)
    x_rotated = x * cos + sin * rotated

    return x_rotated.to(dtype=x.type)



class MoEFeedForward(nn.Module):

    def __init__(self, cfg):
        
        self.num_experts = cfg["num_experts"]
        self.num_experts_per_tok = cfg["num_experts_per_tok"]
        self.emb_dim = cfg["emb_dim"]

        self.gate = nn.Linear(cfg["emb_dim"], cfg["num_experts"], bias=False, dtype=cfg["dtype"])
        self.fc1 = nn.Linear()
        self.fc2 = nn.Linear()
        self.fc3 = nn.Linear()

    def forward(self, x):

        scores = self.gate(x)
        batch, seq_len, _ = x.shape

        topk_scores, topk_indices = torch.topk(scores, dim=-1, k=self.num_experts_per_tok)
        topk_probs = torch.softmax(topk_scores, dim=-1)

        x_flat = x.reshape(batch * seq_len, -1)
        out_flat = torch.zeros(batch * seq_len, -1)

        topk_indices_flat = topk_indices.reshape(-1, self.num_experts_per_tok)
        topk_probs_flat = topk_probs = topk_probs.reshape(-1, self.num_experts_per_tok)

        unique_experts = torch.unique(topk_indices_flat)

        for expert_id_tensor in unique_experts:
            expert_id = int(expert_id_tensor.item())

            mask = topk_indices_flat == expert_id
            if not mask.any():
                continue

            token_mask = mask.any(dim=-1)
            selected_idx = token_mask.nonzero().squeeze(-1)
            if not selected_idx.numel():
                continue

            expert_input = x_flat.index_select(0, selected_idx)
            hidden_output = nn.functional.silu(self.fc1[expert_id](expert_input)) * self.fc2[expert_id](expert_input)
            expert_output = self.fc3[expert_id](hidden_output)

            selected_mask = mask.index_select(0, selected_idx)
            selected_indices = selected_mask.int().argmax(dim=-1)
            expert_probs = torch.gather(topk_probs_flat.index_select(0, selected_idx), dim=1, index=selected_indices)

            out_flat.index_add_(0, selected_idx, expert_probs * expert_output)

        return out_flat


class GroupedQueryAttention(nn.Module):

    def __init__(self, emb_dim, d_out, num_heads, num_kv_groups, qk_norm, dtype):
        super().__init__()
        assert emb_dim % num_heads == 0, "Emb dim must be divisible by number of heads"
        self.head_dim = emb_dim // num_heads
        assert num_heads % num_kv_groups == 0, "Num heads must be divisible by kv groups"
        self.group_size = num_heads // num_kv_groups
        self.num_heads = num_heads
        self.kv_groups = num_kv_groups
        self.emb_dim = emb_dim
        self.d_out = num_heads * self.head_dim

        self.W_queries = nn.Linear(self.emb_dim, self.head_dim * num_heads, bias=False, dtpye=dtype)
        self.W_keys = nn.Linear(self.emb_dim, self.head_dim * num_kv_groups, bias=False, dtpye=dtype)
        self.W_values = nn.Linear(self.emb_dim, self.head_dim * num_kv_groups, bias=False, dtpye=dtype)

        if qk_norm:
            self.q_norm  = RMSNorm(emb_dim, eps=1e-6)
            self.k_norm = RMSNorm(emb_dim, eps=1e-6)
        else:
            self.q_norm = self.k_norm = None
        
        self.proj_out = nn.Linear(self.d_out, self.emb_dim, bias=False, dtype=dtype)

    def forward(self, x, mask, sin, cos):

        batch, seq_len, _ = x.shape

        # [[0.2, 0.1], [0.2, 0.1], [0.2, 0.1], [0.2, 0.1]]
        # [[0.2, 0.1], [0.2, 0.1], [0.2, 0.1], [0.2, 0.1]]


        # [batch_size, seq, embeddings]
        # [batch_size * seq, emb]

        # [batch, seq, emb]
        # [batch, seq, num_heads, head_dim]
        # [batch, seq, head_dim, num_heads]

        # [batch, seq, head_dim, num_heads] queires
        # [batch, seq, num_heads, head_dim] keys

        queries = self.W_queries(x).reshape(batch, seq_len, self.num_heads, self.head_dim).transpose(2, 1)
        keys = self.W_keys(x).reshape(batch, seq_len, self.kv_groups, self.head_dim).transpose(2, 1)
        values = self.W_values(x).reshape(batch, seq_len, self.kv_groups, self.head_dim).transpose(2, 1)

        if self.k_norm:
            keys = self.k_norm(keys)
        if self.q_norm:
            queries = self.q_norm(queries)

        keys = apply_rope(keys, sin, cos)
        queries = apply_rope(queries, sin, cos)

        attn_scors = queries @ keys.transpose(3,2)
        attn_scors = attn_scors.masked_fill(mask, -torch.inf)
        attn_weights = torch.softmax(attn_scors / self.head_dim**0.5, dim=-1)
        context = (attn_weights @ values).reshape(batch, seq_len, self.emb_dim)

        return self.proj_out(context).to(dtype=x.dtype)

class TransformerBlock(nn.Module):

    def __init__(self, cfg):
        super().__init__()

        self.att = GroupedQueryAttention(
            cfg["emb_dim"],
            cfg["d_out"],
            cfg["num_heads"],
            cfg["num_kv_groups"],
            cfg["qk_norm"],
            cfg["dtype"]
        )

        self.ffn = MoEFeedForward(cfg)

        self.rms1 = RMSNorm(cfg["emb_dim"], eps=1e-6)
        self.rms2 = RMSNorm(cfg["emb_dim"], eps=1e-6)

    def forward(self, x, mask, sin, cos):

        shortcut = x
        x = self.rms1(x)
        x = self.att(x, mask, sin, cos)
        x = x + shortcut

        shortcut = x 
        x = self.rms2(x)
        x = self.ffn(x)
        x = x + shortcut

        return x
    

class Qwen3MoE(nn.Module):

    def __init__(self, cfg):

        self.emb_tok = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"], dtype=cfg["dtype"])
        self.trfm_layers = nn.ModuleList([
            TransformerBlock(cfg) for _ in range(cfg["num_layers"])
        ])
        self.rmsnorm = RMSNorm(self["emb_dim"], eps=1e-6)
        self.head_out = nn.Linear(self["emb_dim"], self["vocab_size"], bias=False, dtype=cfg["dtype"])

        sin, cos = compute_rope(cfg["head_dim"], cfg["theta_base"], cfg["context_length"], cfg["dtype"])

        self.register_buffer("sin", sin, persistent=False)
        self.register_buffer("cos", cos, persistent=False)
        self.cfg = cfg


    def forward(self, x):

        x = self.emb_tok(x)

        mask = torch.triu(torch.ones(x.shape[1], x.shape[1], device=x.device, dtype=torch.bool), diagonal=1)
        for layer in self.trfm_layers:
            x = layer(x, mask, self.sin, self.cos)

        x = self.rmsnorm(x)
        logits = self.head_out(x)

        return logits





        







