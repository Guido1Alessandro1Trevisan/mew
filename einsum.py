


import torch
import math

class RoPEEmbeddings():
    
   
   def __init__(self, head_dim, attention_heads, num_kv_heads, theta_base, initial_context_length, rope_scaling, ntk_beta, ntk_alpha, device):

      self.head_dim = head_dim
      self.attention_heads = attention_heads
      self.num_kv_heads = num_kv_heads
      self. theta_base = theta_base
      self.initial_context_length = initial_context_length
      self.rope_scaling = rope_scaling
      self.ntk_beta = ntk_beta
      self.ntk_alpha = ntk_alpha
      self.device = device

   def compute_freq(self):

      freq = torch.arange(0, self.head_dim, 2, dtype=torch.float32, device=self.device) / (self.head_dim // 2)

      if self.rope_scaling > 1:

         half_dim = self.head_dim // 2

         concetration = 1.0 + math.log(self.rope_scaling) * 0.1

         low =(half_dim *
               math.log(self.initial_context_length / (2 * math.pi * self.ntk_beta))
               / math.log(self.theta_base)
         )

         high = (half_dim *
               math.log(self.initial_context_length / (2 * math.pi * self.ntk_alpha))
               / math.log(self.theta_base)
         )
         assert 0 < low < high < half_dim - 1

         ramp = (torch.arange(0, half_dim, dtype=torch.float32, device=self.device) - low) / (high - low)
         mask = 1 - ramp.clamp(0, 1)

         extrapolation = 1.0 / freq
         intrapolation = 1.0 / (freq * self.rope_scaling)

         inv_freq = intrapolation * (1 - mask) + extrapolation * mask

      else:
         
         inv_freq = 1.0 / freq
         concetration = 1.0

      return concetration, inv_freq
   
   def compute_rope(self, seq_len):

      positions = torch.arange(0, seq_len, torch.float32, device=self.device)
      concetration, inv_freq = self.compute_freq()
      freq = torch.einsum("i,j->ij", positions, inv_freq)
      cos = freq.cos() * concetration
      sin = freq.sin() * concetration

      return cos, sin






        

