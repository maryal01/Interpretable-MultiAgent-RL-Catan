"""Method diagram of the MCTS experiment (results/mcts_eval): training -> play-time search -> evaluation.

    python make_method_diagram.py          # -> results/figures/method_diagram.{png,pdf,svg}
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

INK, INK2, MUTED = "#1f1f1f", "#555555", "#8c8c8c"
LINE = "#9a9a9a"
PPO, SAC = "#257de0", "#f47230"
PANEL = {"A": "#eef4fc", "B": "#fdf1ea", "C": "#ecf8f4"}
EDGE = {"A": "#257de0", "B": "#f47230", "C": "#00a07a"}

fig = plt.figure(figsize=(16, 9.6))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 160)
ax.set_ylim(0, 96)
ax.axis("off")
fig.patch.set_facecolor("white")


def box(x, y, w, h, title, body="", ec=LINE, fc="white", lw=1.3, tsize=10, bsize=8.6):
    """x, y = lower-left corner."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.2",
                                ec=ec, fc=fc, lw=lw, zorder=2))
    n = body.count("\n") + 1 if body else 0
    block = 2.3 + n * 2.05                                  # title + body height in data units
    top = y + h / 2 + block / 2
    ax.text(x + w / 2, top, title, ha="center", va="top", fontsize=tsize, fontweight="bold", color=INK, zorder=3)
    if body:
        ax.text(x + w / 2, top - 2.5, body, ha="center", va="top", fontsize=bsize, color=INK2,
                linespacing=1.35, zorder=3)
    return (x, y, w, h)


def arrow(p, q, color=LINE, lw=1.6, style="-|>", rad=0.0, text=None, tx=0, ty=1.2, ls="-"):
    ax.annotate("", xy=q, xytext=p, zorder=4,
                arrowprops=dict(arrowstyle=style, color=color, lw=lw, ls=ls, mutation_scale=14,
                                shrinkA=0, shrinkB=0, connectionstyle=f"arc3,rad={rad}"))
    if text:
        ax.text((p[0] + q[0]) / 2 + tx, (p[1] + q[1]) / 2 + ty, text, ha="center", va="bottom",
                fontsize=8.3, color=INK2, style="italic", zorder=5)


def path(points, color=LINE, lw=1.6, ls="-", text=None, at=None, ha="center", bg=None):
    """Elbow connector through `points`, arrow head on the last segment; optional label at `at`."""
    xs, ys = zip(*points[:-1])
    ax.plot(xs, ys, color=color, lw=lw, ls=ls, zorder=4, solid_capstyle="butt")
    ax.annotate("", xy=points[-1], xytext=points[-2], zorder=4,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, ls=ls, mutation_scale=14, shrinkA=0,
                                shrinkB=0))
    if text:
        ax.text(*at, text, ha=ha, va="center", fontsize=8.3, color=INK2, style="italic", zorder=5,
                bbox=dict(fc=bg, ec="none", pad=1.5) if bg else None)


def panel(key, y, h, title):
    ax.add_patch(FancyBboxPatch((1.5, y), 157, h, boxstyle="round,pad=0,rounding_size=2",
                                ec="none", fc=PANEL[key], zorder=0))
    ax.add_patch(plt.Rectangle((1.5, y + 1.5), 0.8, h - 3, color=EDGE[key], zorder=1, lw=0))
    ax.text(4, y + h - 2.2, f"{key}   {title}", ha="left", va="top", fontsize=12.5, fontweight="bold", color=INK)


R = lambda b: (b[0] + b[2], b[1] + b[3] / 2)
L = lambda b: (b[0], b[1] + b[3] / 2)
T = lambda b: (b[0] + b[2] / 2, b[1] + b[3])
B = lambda b: (b[0] + b[2] / 2, b[1])

# ---------------------------------------------------------------- A. training
panel("A", 64, 31, "Training  —  4 learning agents, bot curriculum, 200 iterations × 6000 steps, simple reward")
a1 = box(5, 70, 25, 18, "Catan environment",
         "Catanatron, 4 players, 8 VP\nplayer trading on, dev cards off\nobs 1023 · 416 actions (masked)\n"
         "reward: 0.1 / VP, ±1 at the end")
a2 = box(35, 70, 25, 18, "Bot curriculum (fixed)",
         "it 0–49:  2 random bots\nit 50–99:  1 value bot\nit 100–199:  2 value bots\nlearners fill the other seats")
a3p = box(66, 80, 30, 9, "Independent PPO",
          "on-policy · clipped loss · GAE (γ .999, λ .9)\nshared critic V(o)", ec=PPO, lw=1.8, bsize=8.2)
a3s = box(66, 69.5, 30, 9, "Independent discrete SAC",
          "off-policy replay · twin Q + targets\nentropy bonus, auto-tuned α", ec=SAC, lw=1.8, bsize=8.2)
ax.text(81, 89.6, "learner (one per run)", ha="center", va="bottom", fontsize=8.3, color=MUTED)
ax.text(81, 79.25, "or", ha="center", va="center", fontsize=8.5, color=MUTED, style="italic")
a4 = box(102, 70, 30, 18, "Exchange condition (RQ2)",
         "none:  4 independent networks\nshared:  one network for all 4\ninterleave:  15 independent iters\n"
         "+ 5 with one averaged update")
a5 = box(137, 70, 17.5, 18, "Checkpoint",
         "iteration 199\nper agent k:\npolicy πₖ\n+ V (PPO) or\nQ1, Q2 (SAC)")
arrow(R(a1), L(a2), text="games")
arrow((60.5, 79), (65.7, 84.5))
arrow((60.5, 79), (65.7, 74))
arrow((96.3, 84.5), (101.7, 79))
arrow((96.3, 74), (101.7, 79))
arrow(R(a4), L(a5))
path([(117, 69.6), (117, 66.6), (47.5, 66.6), (47.5, 69.6)], ls="--",
     text="repeat 200 iterations: collect games → update → next iteration", at=(82, 66.6), bg=PANEL["A"])

# ---------------------------------------------------------------- B. search
panel("B", 22, 39, "Play-time search (evaluation only)  —  at every real decision of the evaluated agent")
b0 = box(5, 38, 17, 13, "Agent's turn", "more than one\nlegal move?")
b1 = box(29, 38, 19, 13, "1  Copy the game", "re-deal opponents' hidden\nhands (same card counts)\n+ own dice RNG",
         bsize=8.1)
b2 = box(54, 38, 21, 13, "2  Select own move", "PUCT, prior π(a | o)\nc = 1; tree over own\nmoves only", bsize=8.1)
b3 = box(81, 38, 21, 13, "3  Simulate the rest", "dice rolls; other seats\nsampled from own π\n(self-model)",
         bsize=8.1)
b4 = box(108, 38, 21, 13, "4  Leaf value", "PPO: V(o)\nSAC: Σₐ π · min(Q1, Q2)\n+ rewards on the way",
         bsize=8.1)
b5 = box(135, 38, 19.5, 13, "Play the most\nvisited move", "", ec=EDGE["B"], lw=1.8)
arrow(R(b0), L(b1), text="sims = 16 / 64", ty=1.0)
arrow(R(b1), L(b2))
arrow(R(b2), L(b3))
arrow(R(b3), L(b4), text="after 4 own moves", ty=1.0)
path([(91.5, 51.4), (91.5, 54.6), (64.5, 54.6), (64.5, 51.4)], ls="--",
     text="next own decision (until depth 4)", at=(78, 54.6), bg=PANEL["B"])
# backup loop: leaf -> back to copy, repeated sims times
path([(118.5, 37.6), (118.5, 33.6), (38.5, 33.6), (38.5, 37.6)], ls="--", color=EDGE["B"], lw=1.5,
     text="5  back up the return (visit counts N, values W)  ·  repeat 16 or 64 times", at=(78.5, 33.6),
     bg=PANEL["B"])
arrow((129.3, 44.5), (134.8, 44.5), text="after all\nsimulations", ty=0.8)
# sims = 0 path
path([(13.5, 37.6), (13.5, 27.5), (140, 27.5), (140, 37.6)], color=MUTED, lw=1.3,
     text="sims = 0 (baseline): sample a ~ π(· | o), no search", at=(78.5, 27.5), bg=PANEL["B"])
# checkpoint feeds the search
arrow(B(a5), (146, 51.5), color=EDGE["A"], lw=1.5, text="networks", tx=5, ty=-1)

# ---------------------------------------------------------------- C. evaluation
panel("C", 1.5, 18, "Evaluation  —  is the agent stronger with search?")
c1 = box(5, 4, 34, 10.5, "Table", "one agent (seat 0 or 1) + 1 value bot + 2 random bots", bsize=8.3)
c2 = box(45, 4, 52, 10.5, "Games",
         "{PPO, SAC} × {none, shared, interleave} × 3 seeds × 2 agents × 10 games\n"
         "same game seeds (map, turn order) for sims = 0, 16, 64", bsize=8.3)
c3 = box(103, 4, 51.5, 10.5, "Metrics",
         "win rate · final VP · rounds · seconds per search\n"
         "gain = per seed, (sims = 16 / 64) − (sims = 0); mean ± 95% CI over seeds", bsize=8.3)
arrow(R(c1), L(c2))
arrow(R(c2), L(c3))
arrow((149.5, 37.6), (149.5, 15), color=EDGE["B"], lw=1.5)

out = Path("results/figures")
out.mkdir(parents=True, exist_ok=True)
for ext in ("png", "pdf", "svg"):
    fig.savefig(out / f"method_diagram.{ext}", dpi=200 if ext == "png" else None, facecolor="white")
print(f"-> {out}/method_diagram.png / .pdf / .svg")
