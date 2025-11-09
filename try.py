

import torch



a = torch.full((10, 10), -float("inf"))
mask = torch.triu(a, diagonal=1)

