"""EWC with a Monte Carlo estimate of the diagonal predictive Fisher."""
import torch
import torch.nn.functional as F
from torch.func import functional_call, grad, vmap

def compute_fisher(model, loader, device, n_samples):
    """Average the squared *per-example* score gradients.

    For each sampled input, draw a label from the model predictive distribution.
    Squaring the gradient of a batch-average loss would not estimate this Fisher.
    """
    model.eval()
    params = {n: p.detach() for n, p in model.named_parameters()}
    fisher = {n: torch.zeros_like(p) for n, p in params.items()}
    def score(p, x, label):
        logits = functional_call(model, p, (x.unsqueeze(0),))
        return F.cross_entropy(logits, label.unsqueeze(0))
    score_grad = vmap(grad(score), in_dims=(None, 0, 0))
    seen = 0
    for x, _ in loader:
        x = x[:n_samples-seen].to(device)
        with torch.no_grad():
            sampled = torch.multinomial(model(x).softmax(1), 1).squeeze(1)
        grads = score_grad(params, x, sampled)
        for n, g in grads.items():
            fisher[n] += g.detach().square().sum(dim=0)
        seen += len(x)
        if seen >= n_samples:
            break
    if not seen:
        raise ValueError("Fisher requires samples.")
    return {n: f / seen for n, f in fisher.items()}

class EWC:
    def __init__(self):
        self.star_params = []
        self.fishers = []

    def add_task(self, model, fisher):
        self.star_params.append({n: p.detach().clone() for n,p in model.named_parameters()})
        self.fishers.append(fisher)

    def penalty(self, model, lam):
        total = next(model.parameters()).new_zeros(())
        for star, fish in zip(self.star_params, self.fishers):
            for n, p in model.named_parameters():
                total = total + (fish[n] * (p - star[n]).square()).sum()
        return 0.5 * lam * total
