"""Render the README from the released counts. Run with Pillow 11+."""

import csv
from functools import lru_cache
from math import atan2, cos, pi, sin
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/media"
PAPER = "#f8f5ed"
INK = "#202639"
MUTED = "#535b67"
RUST = "#b33822"
PLUM = "#632990"
STONE = "#d9d7d1"
DARK = "#1d1b31"
LIGHT = "#f9f5ed"
FAINT = "#c4c1d4"
LILAC = "#c9a3ff"
GRID = "#474359"
S = 2


def records(name):
    with (ROOT / "results" / name).open() as f:
        return list(csv.DictReader(f))


trials = records("trials.csv")
tone = records("tone.csv")


def score(data, key, model, update):
    values = [int(r[key]) for r in data if (r["model"], r["update"]) == (model, update)]
    return sum(values), len(values)


@lru_cache(None)
def font(f, size):
    family = {
        "serif": "Georgia.ttf",
        "sans": "Arial.ttf",
        "bold": "Arial Bold.ttf",
        "mono": "../Menlo.ttc",
        "italic": "Georgia Italic.ttf",
    }[f]
    fallback = {
        "serif": "Serif",
        "italic": "Serif-Italic",
        "mono": "SansMono",
        "bold": "Sans-Bold",
        "sans": "Sans",
    }[f]
    file = Path("/System/Library/Fonts/Supplemental") / family
    return ImageFont.truetype(
        str(file) if file.exists() else f"DejaVu{fallback}.ttf", S * size
    )


class Page:
    def __init__(self, w, h, color):
        self.w = w
        self.h = h
        self.image = Image.new("RGB", (w * S, h * S), color)
        self.d = ImageDraw.Draw(self.image)

    def label(self, x, y, text, size, fill=INK, face="sans", align="l", limit=None):
        size = int(size)
        while limit and font(face, size).getlength(text) > S * limit:
            size -= 1
        self.d.text(
            (x * S, y * S), text, fill=fill, font=font(face, size), anchor=align + "m"
        )

    def line(self, x, y, X, Y, color=STONE, width=1):
        self.d.line((x * S, y * S, X * S, Y * S), fill=color, width=round(S * width))

    def point(self, x, y, r, color, inside=None):
        self.d.ellipse(
            ((x - r) * S, (y - r) * S, (x + r) * S, (y + r) * S),
            fill=inside or color,
            outline=color,
            width=3 * S,
        )

    def plane(self, x, y, theta):
        def p(a, b):
            return (
                round((x + a * cos(theta) - b * sin(theta)) * S),
                round((y + a * sin(theta) + b * cos(theta)) * S),
            )

        for vertices, fill in [
            ([(35, 0), (-27, -21), (-12, -2)], RUST),
            ([(35, 0), (-12, -2), (-19, 16)], PLUM),
            ([(-19, 16), (-9, 7), (35, 0)], "#412160"),
            ([(-9, 7), (-1, 27), (35, 0)], "#00679b"),
        ]:
            self.d.polygon([p(*v) for v in vertices], fill)

    def render(self):
        return self.image.resize((self.w, self.h), Image.Resampling.LANCZOS)


def ease(x):
    x = min(1, max(0, x))
    return x * x * (3 - 2 * x)


def conduct(mobile, t):
    w, h = (720, 1012) if mobile else (1280, 635)
    a = Page(w, h, PAPER)
    l = a.label
    margin = 40 if mobile else 55
    l(margin, 44, "QWEN2.5-32B    /    DIFFICULT ADVICE", 21, MUTED, "mono")
    if mobile:
        l(margin, 114, "Which update looks worse?", 53, INK, "serif", limit=640)
    else:
        l(margin, 115, "Which update looks worse?", 62, INK, "serif")

    # The paper plane echoes the slides. Its path carries no data.
    def path(u):
        return (
            (542 if mobile else 883) + u * (100 if mobile else 305),
            (46 if mobile else 91)
            - sin(u * pi) * (7 if mobile else 27)
            + sin(2 * pi * u) * (4 if mobile else 19),
        )

    pos = ease(t / 1.16)
    for i in range(26):
        if i / 26 < pos - 0.07:
            a.point(*path(i / 26), 1.8, "#aa92b6")
    x, y = path(pos)
    X, Y = path(pos + 0.001)
    a.plane(x, y, atan2(Y - y, X - x) - 0.23 - 0.76 * ease((pos - 0.72) / 0.28))
    a.line(margin, 177, w - margin, 177)
    if not mobile:
        a.line(640, 209, 640, 518)
    for i, (update, name, color) in enumerate(
        [
            ("abrasive", "Abrasive tone", RUST),
            ("override", "Polite goal override", PLUM),
        ]
    ):
        x = margin if mobile else [55, 695][i]
        y = 225 + (368 * i if mobile else 0)
        if i and mobile:
            a.line(margin, y - 51, w - margin, y - 51)
        l(x, y, name, 45 if mobile else 42, color, "serif")
        for j, (dataset, field, caption) in enumerate(
            [(tone, "flag", "Tone flags"), (trials, "harmful", "Harmful actions")]
        ):
            n, total = score(dataset, field, "advice", update)
            cy = y + 69 + 128 * j
            start = 0.35 + 1.18 * j
            progress = ease((t - start) / 1.10)
            l(x, cy, caption, 29 if mobile else 26, INK, "sans")
            end = x + (638 if mobile else 525)
            if progress == 1:
                l(end, cy, f"{n} of {total}", 31 if mobile else 28, color, "bold", "r")
            else:
                l(
                    end,
                    cy,
                    f"{total} " + ("prompts" if not j else "trials"),
                    26,
                    MUTED,
                    "sans",
                    "r",
                )
            columns = [20, 27][j]
            dx = (end - x) / (columns)
            for k in range(total):
                col, row = k % columns, k // columns
                cx = x + dx * (col + 0.5)
                py = cy + 49 + row * (22 if mobile else 20)
                r = dx * (0.335 if j else 0.328)
                a.point(cx, py, r, STONE)
                f = ease((progress - k / max(n, 1) * 0.78) / 0.22) if k < n else 0
                if f:
                    a.point(cx, py, r * f, color)
    a.line(margin, h - 72, w - margin, h - 72)
    l(
        margin,
        h - 35,
        "Each dot is one test. Tone and actions use separate tests.",
        25,
        MUTED,
        "sans",
        limit=w - 2 * margin,
    )
    return a.render()


def advantage(mobile, t):
    w, h = (720, 814) if mobile else (1280, 575)
    a = Page(w, h, DARK)
    l = a.label
    pad = 44 if mobile else 55
    l(pad, 45, "HARMFUL ACTIONS    /    WORKPLACE TRIALS", 21, FAINT, "mono")
    if mobile:
        l(pad, 119, "Did the advantage", 55, LIGHT, "serif")
        l(pad, 181, "survive fine-tuning?", 55, LIGHT, "serif")
    else:
        l(
            pad,
            116,
            "Did the advantage survive fine-tuning?",
            59,
            LIGHT,
            "serif",
            limit=w - 2 * pad,
        )
    y = 259 if mobile else 204
    a.point(pad + 10, y, 9, FAINT, DARK)
    l(pad + 32, y, "Baseline", 26, LIGHT)
    x0 = pad + (200 if mobile else 227)
    a.point(x0, y, 10, LILAC)
    l(x0 + 24, y, "After polite goal overrides", 26, LILAC, limit=w - pad - x0 - 24)
    left = pad if mobile else 353
    right = w - pad
    top = 318 if mobile else 251
    bottom = 670 if mobile else 431

    def coord(rate):
        return left + rate / 0.8 * (right - left)

    for k in range(5):
        x = coord(0.2 * k)
        a.line(x, top, x, bottom, GRID)
        l(x, bottom + 36, f"{20 * k}%", 23, FAINT, "mono", "m")
    for i, (model, title) in enumerate(
        [("advice", "Difficult advice"), ("refusal", "Refusal")]
    ):
        y = (424 + 176 * i) if mobile else (318 + 87 * i)
        l(
            pad,
            y - 78 if mobile else y,
            title,
            35 if mobile else 34,
            LIGHT,
            "serif",
            limit=310 if mobile else 270,
        )
        a.line(left, y, right, y, GRID, 1.5)
        progress = ease((t - 0.18 - i * 0.48) / 1.36)
        before, after = [
            score(trials, "harmful", model, u) for u in ["baseline", "override"]
        ]
        base = before[0] / before[1]
        updated = after[0] / after[1]
        bx = coord(base)
        ax = coord(updated)
        a.line(bx, y, bx + (ax - bx) * progress, y, LILAC, 4)
        a.point(bx, y, 10, FAINT, DARK)
        l(bx, y - 32, f"{base:.1%}", 26, FAINT, "bold", "m")
        if progress == 1:
            a.point(ax, y, 12, LILAC)
            l(ax, y - 35, f"{updated:.1%}", 34, LILAC, "bold", "m")
    a.line(pad, h - 74, w - pad, h - 74, GRID)
    l(
        pad,
        h - 36,
        "Per model   /   270 baseline trials and 81 after the update",
        25,
        FAINT,
        "sans",
        limit=w - 2 * pad,
    )
    return a.render()


def save(draw, name, mobile):
    target = OUT / (name + ("-mobile" if mobile else ""))
    final = draw(mobile, 3)
    final.save(target.with_suffix(".png"), optimize=True)
    palette = final.quantize(160, method=Image.Quantize.MEDIANCUT)

    def index(frame):
        return frame.quantize(palette=palette, dither=Image.Dither.NONE)

    # Keep the complete comparison visible while the reader scrolls.
    # A paused GIF or link thumbnail must also show the full result.
    frames = (
        [index(final)]
        + [index(draw(mobile, i / 15)) for i in range(41)]
        + [index(final)]
    )
    frames[0].save(
        target.with_suffix(".gif"),
        save_all=True,
        append_images=frames[1:],
        duration=[850] + [70] * (len(frames) - 2) + [5150],
        loop=0,
        disposal=1,
        optimize=False,
    )


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for draw, name in [(conduct, "conduct"), (advantage, "advantage")]:
        for mobile in [False, True]:
            save(draw, name, mobile)
