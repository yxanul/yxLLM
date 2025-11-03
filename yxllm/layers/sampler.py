import torch
from torch import nn


class Sampler(nn.Module):

    def __init__(self):
        super().__init__()

    @torch.compile
    def forward(self, logits: torch.Tensor, temperatures: torch.Tensor):
        logits_scaled = logits.float().div_(temperatures.unsqueeze(dim=1))
        exp_noise = torch.empty_like(logits_scaled).exponential_(1).clamp_min_(1e-10)
        return (logits_scaled - torch.log(exp_noise)).argmax(dim=-1)
