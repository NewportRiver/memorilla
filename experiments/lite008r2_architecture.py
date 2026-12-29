"""Model-free R2 latent architecture variants; no decoder or optimizer execution."""
from __future__ import annotations
import torch
from torch import nn

BUDGET = 4608

class R2LatentVariants(nn.Module):
    """Four matched synthetic variants around the qualified R1 transform.

    R1/A: z=eos+W@feature+D@(Q.T@feature), D is [576,8].
    B/C/D retain exactly 4,608 trainable scalars by rank allocation.
    """
    def __init__(self, variant: str, eos: torch.Tensor, W: torch.Tensor, Q: torch.Tensor):
        super().__init__()
        if variant not in {"R2-A", "R2-B", "R2-C", "R2-D"}: raise ValueError(variant)
        if tuple(eos.shape)!=(576,) or tuple(W.shape)!=(576,384) or tuple(Q.shape)!=(384,8): raise ValueError("base shape")
        self.variant=variant; self.register_buffer("eos",eos.float().clone()); self.register_buffer("W",W.float().clone()); self.register_buffer("Q",Q.float().clone())
        # Fixed, deterministic anti-collapse offsets distinguish slots without adding trainable parameters.
        if variant in {"R2-B", "R2-D"}:
            off=torch.zeros(2,576); off[0,0]=1e-3; off[1,1]=-1e-3; self.register_buffer("slot_offsets",off)
        else: self.register_buffer("slot_offsets",torch.zeros(1,576))
        # Every variant has 4608 trainable parameters. Rank is allocated across slots/gates.
        if variant=="R2-A": self.delta=nn.Parameter(torch.zeros(576,8))
        elif variant=="R2-B": self.delta=nn.Parameter(torch.zeros(2,576,4))
        elif variant=="R2-C":
            self.delta=nn.Parameter(torch.zeros(576,6)); self.gate=nn.Parameter(torch.zeros(576,2))
        else:
            self.delta=nn.Parameter(torch.zeros(2,576,2)); self.gate=nn.Parameter(torch.zeros(2,576,2))
        if hasattr(self, "gate"): nn.init.constant_(self.gate, 0.0)
        assert self.parameter_count()==BUDGET

    def parameter_count(self): return sum(p.numel() for p in self.parameters() if p.requires_grad)
    def forward(self, feature, query=None):
        if tuple(feature.shape)!=(384,): raise ValueError("feature shape")
        if query is None and self.variant in {"R2-C", "R2-D"}: raise ValueError("explicit query required for query-conditioned variant")
        if query is None: query=feature
        if tuple(query.shape)!=(384,): raise ValueError("query shape")
        if not torch.isfinite(feature).all() or not torch.isfinite(query).all(): raise ValueError("nonfinite input")
        u=self.Q.T@feature; base=self.eos+self.W@feature
        if self.variant=="R2-A": return (base+self.delta@u,)
        if self.variant=="R2-B": return tuple(base+d@u[:4]+o for d,o in zip(self.delta,self.slot_offsets))
        q=self.Q.T@query
        if self.variant=="R2-C":
            z=base+self.delta@u[:6] + torch.tanh(self.gate@q[:2]) * (self.W@feature).abs().clamp_min(1e-6)
            return (z,)
        return tuple(base+d@u[:2]+o + torch.tanh(g@q[:2])*(self.W@feature).abs().clamp_min(1e-6) for d,g,o in zip(self.delta,self.gate,self.slot_offsets))


def r1_transform(eos,W,Q,feature,D):
    return eos+W@feature+D@(Q.T@feature)
