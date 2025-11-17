
import torch
import math

def apply_rope(x, sin, cos):

    cos = cos[None, None, :, :]
    sin = sin[None, None, :, :]


class RopeEmbeddings():

    def __init__(
        self,
        head_dim,
        theta_base,
        ntk_beta,
        ntk_alpha,
        scaling_factor,
    ):
        self.head_dim = head_dim
        self.theta_base = theta_base
        self.ntk_beta = ntk_beta
        self.ntk_alpha = ntk_alpha
        self.scaling_factor = scaling_factor

    def compute_freq(self):

        freqs = self.theta_base ** (torch.arange(0, self.head_dim, 2) // self.head_dim)

        if self.scaling_factor > 1:

            half_d = self.head_dim // 2
            
            concentration = 1 + 0.1 * math.log(self.scaling_factor)

            low = (half_d *
                math.log(self.scaling_factor / (2 * math.pi * self.ntk_beta)) /
                math.log(self.theta_base)
            )

            high = (half_d *
                math.log(self.scaling_factor / (2 * math.pi * self.ntk_alpha)) /
                math.log(self.theta_base)
            )

            ramp = (torch.arange(0, half_d) - low) / (high - low)
            mask = 1 - ramp.clamp(0, 1)

            interploation = 1 / (freqs * self.scaling_factor)
            extrapolation = 1 / freqs

            inv_freqs = extrapolation (mask) + interploation * (1 - mask) 

        else:
            inv_freqs = 1 / freqs
            concentration = 1.0

        return inv_freqs, concentration
    
    def compute_rope(self, seq_len):

        positions = torch.arange(0, seq_len, dtype=torch.float32)
        concentration, inv_freqs = self.compute_freq()

        sin = positions * inv_freqs[None, None, :] * concentration
        cos = positions * inv_freqs[None, None, :] * concentration

        return sin, cos

