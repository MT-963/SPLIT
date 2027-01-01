"""The mathematical part of the phase 4 validation: all seven objectives on the same fixed outputs, and what the smoke tests
measured. Called by scripts/phase4.py validate; writes nothing itself.

    python scripts/phase4_validate.py      the comparison on fixed outputs alone, on the CPU
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from splitlib.model import ModelOutput                                                 # noqa: E402
from splitlib.objective import SplitObjective                                          # noqa: E402


def fixed_outputs(scale: float, seed: int = 0, parents: int = 64, dim: int = 128):
    """A made-up batch of 64 pairs. `scale` sets the typical logit: about 1 early in training, about 10 late."""
    g = torch.Generator().manual_seed(seed)
    label = torch.arange(parents) % 2
    t = 2.0 * label - 1
    s = t * scale + 0.6 * scale * torch.randn(parents, generator=g)
    s_proc = s - t * 0.4 * scale * torch.rand(parents, generator=g) + 0.2 * scale * torch.randn(parents, generator=g)
    z = torch.randn(parents, dim, generator=g)
    z = torch.cat([z, z + 0.5 * torch.randn(parents, dim, generator=g)])
    w = torch.randn(dim, generator=g)
    w = w / w.norm()
    target = torch.cat([s, s_proc])
    z = (z + (target - z @ w)[:, None] * w).requires_grad_(True)               # z @ w equals the chosen logits
    pid, view = torch.arange(parents).repeat(2), torch.arange(2).repeat_interleave(parents)
    batch = SimpleNamespace(parent_id=pid, view=view, label=label.repeat(2), family_index=view)
    return ModelOutput(h=z, z_a=z, spoof_logit=z @ w), batch


def compare(configs: list, names: list[str]) -> dict:
    """Raw and weighted losses, and the gradient size of each weighted term at the logits, on identical outputs."""
    out = {}
    for label, scale in (("early, |logit| about 1", 1.0), ("late, |logit| about 10", 10.0)):
        rows = {}
        for name, cfg in zip(names, configs):
            o, b = fixed_outputs(scale)
            objective = SplitObjective(cfg.objective, cfg.run.seed)
            r = objective(o, b, (0, 0))
            d = objective.describe(o, b, (0, 0))
            rows[name] = {"raw": {k: float(v.detach()) for k, v in r.raw.items()}, "weighted": {k: float(v.detach()) for k, v in r.weighted.items()},
                          "total": float(r.total.detach()),
                          "logit_gradient_norm": {k: 0.0 if g is None else float(g.norm()) for k, v in r.weighted.items()
                                                  for g in torch.autograd.grad(v, o.spoof_logit, retain_graph=True, allow_unused=True)},
                          **{k: {c: d[c][k] for c in ("bonafide", "spoof")} for k in ("capped", "active", "target_differs_from_own")
                             if k in d["bonafide"]}}
        out[label] = rows
    return out


def report(preflight: dict, smoke: dict, configs: list, names: list[str]) -> dict:
    fixed = compare(configs, names)
    late = next(v for k, v in fixed.items() if k.startswith("late"))
    checks = {
        "preflight": all(r["ok"] for r in preflight["checks"]),
        "smoke: seven variants, same schedule": len(smoke["variants"]) == len(names)
        and len({v["schedule_sha256"] for v in smoke["variants"].values()}) == 1,
        "smoke: originals trained through BCE": all(v["first"]["monitors"]["pairs"][c]["bce_original"] > 0
                                                    for v in smoke["variants"].values() for c in ("bonafide", "spoof")),
        # the parameters start equal and the first batch is the same, so the classification loss of update 1 must be too
        "smoke: identical first classification loss": len({round(v["first"]["raw"]["cls"], 5) for v in smoke["variants"].values()}) == 1,
        "fixed outputs: same classification loss": len({r["raw"]["cls"] for r in late.values()}) == 1,
        "fixed outputs: D4 has the margin term of D3": late["D4-COS-DAC"]["raw"]["dac"] == late["D3-ADAPTIVE-DAC"]["raw"]["dac"],
    }
    return {"passed": all(checks.values()), "checks": checks, "objectives_on_fixed_outputs": fixed,
            "smoke": {k: {"seconds_per_update": v["seconds_per_update"], "peak_memory_gb": v["peak_memory_gb"], "first": v["first"],
                          "last": v["last"]} for k, v in smoke["variants"].items()}}


if __name__ == "__main__":
    import phase4
    from splitlib.config import Config, build
    print(json.dumps(compare([build(Config, phase4.variant_config(n)) for n in phase4.VARIANTS], list(phase4.VARIANTS)), indent=1))
