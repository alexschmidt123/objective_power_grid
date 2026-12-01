"""Case-indexed routing noise, independent of bank draws, chunking and device."""
import torch

def route_noise(seed, start, count, horizon, device):
    rows = []
    for case in range(start, start + count):
        rng = torch.Generator(device='cpu').manual_seed(seed + 100003 * case)
        rows.append(torch.randn(horizon, 3, generator=rng, dtype=torch.float64))
    return torch.stack(rows).to(device)
