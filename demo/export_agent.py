"""Package a training checkpoint as the web demo's agent: drops the optimizer and critic, records where it came from.
    python demo/export_agent.py SOURCE.pt [--out demo/agent.pt] [--note "5.60 VP / 27.7% vs 3 value bots"]"""
import argparse

import torch

p = argparse.ArgumentParser()
p.add_argument("source")
p.add_argument("--out", default="demo/agent.pt")
p.add_argument("--note", default="")
a = p.parse_args()
ckpt = torch.load(a.source, map_location="cpu", weights_only=False)
out = {k: v for k, v in ckpt.items() if k not in ("optimizer", "critic")}
out["source"] = a.source
out["note"] = a.note
torch.save(out, a.out)
print(f"{a.out}: policy of {a.source} (iteration {ckpt['iteration']}, spot_head={ckpt.get('spot_head')}, "
      f"trading={ckpt.get('trade_weight', 0) > 0})")
