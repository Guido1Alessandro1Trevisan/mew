

from torch import nn
import torch.nn.functional as F
import torch
import torch.distributed as dist


def divide(numerator, denomenator):
    assert numerator % denomenator == 0, "num has to be divisible bly den"
    return numerator // denomenator


class LinearBase(nn.Module):

    def __init__(self, input_size, output_size, bias, tp_dim: int | None = None):

        self.tp_rank = dist.get_rank()
        self.tp_size = dist.get_world_size()
        self.tp_dim = tp_dim
        self.weights = nn.Parameter(
            torch.zeros(output_size, input_size)
        )
        self.weights.weight_loader = self.weight_loader
        if bias:
            self.bias = nn.Parameter(torch.zeros(output_size))
            self.bias.weight_loader = self.weight_loader

    def forward(self, x):
        return NotImplemented
    

class ReplicateLayer(LinearBase):

    def __init__(self, input_size, output_size, bias):
        super().__init__(input_size, output_size, bias)

    def weight_loader(self, params: nn.Parameter, loaded_weights: torch.Tensor):
        params.data.copy_(loaded_weights)

    def forward(self, x):
        return F.linear(x, self.weights, self.bias)
    

class ColumnParallelLinear(LinearBase):

    def __init__(self, input_size, output_size, bias):
        tp_size = dist.get_world_size()
        super().__init__(input_size, divide(output_size, tp_size), bias, 0)

    def weight_loader(self, params: nn.Parameter, loaded_weights: torch.Tensor):
        params_data = params.data
        shard_size = params_data.size(self.tp_dim)
        shard_offset = self.tp_rank * shard_size
        loaded_weights = loaded_weights.narrow(self.tp_dim, shard_offset, shard_size)
        params_data.copy_(loaded_weights)
    
    def forward(self, x):
        return F.linear(x, self.weights, self.bias)
    

class MergedColumnParallel(ColumnParallelLinear):

    def __init__(self, input_size, output_sizes, bias):

        self.output_sizes = output_sizes
        super().__init__(input_size, sum(output_sizes), bias)


    def weight_loader(self, params: nn.Parameter, loaded_weights: torch.Tensor, sharded_weight_id: int):

        params_data = params.data
        shard_size = sum(self.output_sizes[:sharded_weight_id]) // self.tp_size
        shard_offset = self.output_sizes[sharded_weight_id] // self.tp_size
        params_data = params_data.narrow(self.tp_dim, shard_offset, shard_size)
        loaded_weights = loaded_weights.chunk(self.tp_size, self.tp_dim)[self.tp_rank]
        params_data.copy_(loaded_weights)


class QKVColumnParallel(ColumnParallelLinear):

    def __init__(
            self, 
            hidden_size,
            num_attn_heads,
            num_kv_heads,
            head_size, 
            bias
        ):

        tp_size = dist.get_world_size()
        self.num_attn_heads = num_attn_heads //tp_size
        self.num_kv_heads = num_kv_heads // tp_size
        self.head_size = head_size
        output_size = (self.num_attn_heads + 2 * self.num_kv_heads) * head_size

        super().__init__(hidden_size, output_size, bias)

    def weight_loader(self, params: nn.Parameter, loaded_weights: torch.Tensor, sharded_weight_id: str):

        params_data = params.data
        assert sharded_weight_id in ["q", "k", "v"], "Invalid weight id"
        if sharded_weight_id == "q":
            shard_size = self.head_size * self.num_attn_heads
            shard_offset = 0
        elif sharded_weight_id == "k":
            shard_size = self.head_size * self.num_kv_heads
            shard_offset = self.head_size * self.num_attn_heads
        else:
            shard_size = self.head_size * self.num_kv_heads
            shard_offset = self.head_size * (self.num_attn_heads + self.num_kv_heads)
        params_data = params_data.narrow(self.tp_dim, shard_offset, shard_size)
        loaded_weights = loaded_weights.chunk(2, self.tp_dim)[self.tp_rank]
        params_data.copy_(loaded_weights)

class RowParallelLinear(LinearBase):

    def __init__(self, input_size, output_size, bias):

        tp_size = dist.get_world_size()
        super().__init__(divide(input_size, tp_size), output_size, bias, 1)

    def weight_loader(self, params: nn.Parameter, loaded_weights: torch.Tensor):
        params_data = params.data
        shard_size = params_data.size(self.tp_dim)
        shard_offset = self.tp_rank * shard_size
        loaded_weights = loaded_weights.narrow(self.tp_dim, shard_offset, shard_size)
        params_data.copy_(loaded_weights)

    def forward(self, x):
        y = F.linear(x, self.weights, self.bias if self.tp_rank == 0 else None)
        if self.tp_size > 1:
            dist.all_reduce(y)
        return y




