
import torch
from torch import nn
import triton
from triton.language as tl



@triton.jit
def store_kvcache_kernel(
    value_ptr,
    value_stride,
    key_ptr,
    key_stride,
    key_cache_ptr,
    value_cache_ptr,
    slot_mapping_str,
    D
):
    idx = tl.program(0)
    slot = tl.load(slot_mapping_str + idx)
    key_offset = idx * value_stride + tl.arange(0, D)
    value_offset = idx * key_stride + tl.arange(0, D)
    key = tl.load(key_ptr + key_offset)
    value = tl.load(value_ptr + value_offset)
    cache_offset = slot * D + tl.arange(0, D)
    tl.store(key_cache_ptr + cache_offset, key)
    tl.store(value_cache_ptr + cache_offset, value)
    
