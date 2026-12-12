"""Draw the demo's board tiles: flat hexes in each resource's natural colour with a light motif, the same size and
shape as Catanatron's (viewBox 346 x 400, pointy top). demo/setup_ui.sh copies them over Catanatron's tile_*.svg.
    python demo/ui/make_tiles.py          (writes demo/ui/assets/tile_*.svg)"""
from pathlib import Path

OUT = Path(__file__).resolve().parent / "assets"
HEX = "M173,6 L340,102.5 L340,297.5 L173,394 L6,297.5 L6,102.5 Z"
EDGE = "#151313"  # the board's background: a dark seam between tiles
# Same colours as poster_figures/make_board.py; demo/setup_ui.sh gives the resource cards these too.
COLORS = {"wood": "#3f7d3a", "brick": "#b5562f", "sheep": "#9cc95a", "wheat": "#e3b23c", "ore": "#7d8590",
          "desert": "#dccb9f", "maritime": "#2f6fa3"}
# Motifs stay in the top and bottom thirds: the number token sits in the middle.
TOP, BOTTOM = (60, 150), (250, 345)


def trees():
    out = []
    for x, y in [(118, 140), (173, 105), (228, 140), (95, 315), (150, 345), (205, 345), (255, 300)]:
        out.append(f'<rect x="{x - 4}" y="{y}" width="8" height="14" fill="#5b3a1e"/>')
        for dy, w in ((0, 26), (-20, 21), (-38, 15)):
            out.append(f'<polygon points="{x},{y + dy - 30} {x - w},{y + dy + 4} {x + w},{y + dy + 4}" '
                       f'fill="#2a5a28"/>')
    return out


def bricks():
    out = []
    for y0, y1 in (TOP, BOTTOM):
        for row, y in enumerate(range(y0, y1, 30)):
            out.append(f'<line x1="0" y1="{y}" x2="346" y2="{y}" stroke="#d98a63" stroke-width="5"/>')
            for x in range(-40 + 30 * (row % 2), 346, 60):
                out.append(f'<line x1="{x}" y1="{y}" x2="{x}" y2="{y + 30}" stroke="#d98a63" stroke-width="5"/>')
    return out


def sheep():
    out = ['<path d="M0,165 C60,120 120,125 173,150 C226,125 286,120 346,165 L346,0 L0,0 Z" fill="#8ab84b"/>',
           '<path d="M0,255 C70,295 120,290 173,265 C230,295 290,290 346,250 L346,400 L0,400 Z" fill="#8ab84b"/>']
    for x, y in [(118, 112), (226, 100), (173, 135), (105, 318), (245, 312), (172, 352)]:
        out += [f'<ellipse cx="{x}" cy="{y}" rx="21" ry="14" fill="#f4f1e8"/>',
                f'<circle cx="{x + 20}" cy="{y - 5}" r="7.5" fill="#3a3936"/>',
                f'<line x1="{x - 9}" y1="{y + 12}" x2="{x - 9}" y2="{y + 22}" stroke="#3a3936" stroke-width="4"/>',
                f'<line x1="{x + 9}" y1="{y + 12}" x2="{x + 9}" y2="{y + 22}" stroke="#3a3936" stroke-width="4"/>']
    return out


def wheat():
    out = []
    for base, xs in ((150, range(70, 290, 30)), (360, range(55, 300, 30))):
        for x in xs:
            out.append(f'<line x1="{x}" y1="{base}" x2="{x + 6}" y2="{base - 70}" stroke="#b98618" stroke-width="4"/>')
            for k in range(4):
                y = base - 74 + 13 * k
                out += [f'<ellipse cx="{x + 6 - 6 - 0.4 * k}" cy="{y}" rx="4.5" ry="8" fill="#c99520" '
                        f'transform="rotate(-25 {x + 6 - 6} {y})"/>',
                        f'<ellipse cx="{x + 6 + 6 - 0.4 * k}" cy="{y}" rx="4.5" ry="8" fill="#c99520" '
                        f'transform="rotate(25 {x + 6 + 6} {y})"/>']
    return out


def mountains():
    out = []
    for x, y, h in [(118, 158, 95), (226, 150, 82), (95, 352, 80), (173, 368, 104), (252, 350, 78)]:
        out.append(f'<polygon points="{x - h * .7},{y} {x},{y - h} {x + h * .7},{y}" fill="#5f6670"/>')
        out.append(f'<polygon points="{x - h * .2},{y - h * .72} {x},{y - h} {x + h * .2},{y - h * .72} '
                   f'{x + h * .07},{y - h * .66} {x - h * .07},{y - h * .7}" fill="#eef1f4"/>')
    return out


def dunes():
    return [f'<path d="M{x0},{y} q{w / 2},-{w / 5} {w},0" fill="none" stroke="#c4ad78" stroke-width="7"/>'
            for x0, y, w in [(40, 120, 120), (180, 140, 120), (90, 165, 90), (40, 300, 120), (190, 290, 110),
                             (110, 340, 120)]]


def waves():
    return [f'<path d="M{x0},{y} q15,-12 30,0 t30,0 t30,0" fill="none" stroke="#5d95c4" stroke-width="6"/>'
            for x0, y in [(70, 110), (190, 120), (120, 150), (60, 290), (200, 300), (120, 335)]]


MOTIFS = {"wood": trees, "brick": bricks, "sheep": sheep, "wheat": wheat, "ore": mountains, "desert": dunes,
          "maritime": waves}


def tile(name):
    body = "\n    ".join(MOTIFS[name]())
    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 346 400">
  <defs><clipPath id="hex"><path d="{HEX}"/></clipPath></defs>
  <path d="{HEX}" fill="{COLORS[name]}"/>
  <g clip-path="url(#hex)">
    {body}
  </g>
  <path d="{HEX}" fill="none" stroke="{EDGE}" stroke-width="12" stroke-linejoin="round"/>
</svg>
'''


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for name in COLORS:
        (OUT / f"tile_{name}.svg").write_text(tile(name))
    print("wrote", ", ".join(f"tile_{n}.svg" for n in COLORS), "to", OUT)
