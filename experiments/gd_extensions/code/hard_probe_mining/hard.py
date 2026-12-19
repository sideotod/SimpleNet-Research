import math
import torch
import torch.nn.functional as F


def hard(s, t, h):
    """Hard-pixel Huber: scores s regress to targets t only where they underpredict, in the hardest 20% of each target quartile."""
    s, t = s.reshape(-1), t.detach().reshape(-1)
    n = len(t)
    if n == 0:
        return s.sum() * 0.0
    order = torch.sort(t, stable=True).indices
    u, picked = t - s, []  # u > 0: s is below its target
    for b in range(4):
        idx = order[(b*n+3)//4:((b+1)*n+3)//4]
        if len(idx):
            k = math.ceil(0.2 * len(idx))
            ub = u[idx]
            picked.append(ub[torch.sort(ub.detach(), descending=True, stable=True).indices[:k]])
    p = torch.cat(picked)
    # nonpositive -> 0; denominator stays the selected count
    return F.huber_loss(p.clamp_min(0), torch.zeros_like(p), delta=h, reduction="sum") / (h * len(p))


if __name__ == "__main__":
    t = torch.arange(40.0)
    s = (t - 3).requires_grad_()
    assert hard(s, t, 1.0).item() > 0 and hard(s + 100, t, 1.0).item() == 0
    hard(s, t, 1.0).backward()
    assert hard(t[:0], t[:0], 1.0).item() == 0
