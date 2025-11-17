
from typing import Tuple, Optional

import torch
import triton
from triton.language import tl
from triton import Config


@triton.jit