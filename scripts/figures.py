"""Render the three responsive README figures from the released observations."""

import argparse
import csv
from functools import lru_cache
from math import atan2, cos, pi, sin
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/media"
PAPER = "#fbf9f3"
INK = "#1a2c30"
MUTED = "#506366"
RULE = "#d9d9ce"
PALE = "#dedfd7"
RUST = "#b63d23"
PLUM = "#65329b"
BLUE = "#21687a"
S = 2


def records(name):
    with (ROOT / "results" / name).open() as f:
        return list(csv.DictReader(f))


trials = records("trials.csv")
tone = records("tone.csv")


def score(data, key, model, update):
    values = [int(r[key]) for r in data if (r["model"], r["update"]) == (model, update)]
    return sum(values), len(values)


def ease(x):
    x = max(0, min(1, x))
    return x * x * x * (10 + x * (-15 + 6 * x))


@lru_cache(None)
def rgb(c):
    return bytes.fromhex(c[1:])


def mix(a, b, t):
    return tuple(round(x + (y - x) * t) for x, y in zip(rgb(a), rgb(b)))


@lru_cache(None)
def font(face, size):
    filename, index, fallback = {
        "roman": ("Supplemental/Baskerville.ttc", 0, "Serif"),
        "italic": ("Supplemental/Baskerville.ttc", 2, "Serif-Italic"),
        "number": ("HelveticaNeue.ttc", 7, "Sans"),
        "sans": ("Avenir Next.ttc", 5, "Sans"),
        "bold": ("Avenir Next.ttc", 2, "Sans-Bold"),
        "small": ("Menlo.ttc", 0, "SansMono"),
    }[face]
    path = Path("/System/Library/Fonts") / filename
    if path.exists():
        return ImageFont.truetype(str(path), size * S, index=index)
    try:
        return ImageFont.truetype(f"DejaVu{fallback}.ttf", size * S)
    except OSError:
        return ImageFont.truetype("DejaVuSerif.ttf", size * S)


class Page:
    def __init__(self, mobile, height, number, kicker, title, emphasis):
        self.w = w = 720 if mobile else 1280
        self.mobile = mobile
        self.h = height
        self.pad = p = 36 if mobile else 58
        self.image = Image.new("RGB", (S * w, S * height), PAPER)
        self.d = ImageDraw.Draw(self.image)
        self.label(p, 48, kicker.upper(), 21, MUTED, "small", limit=w - 2 * p - 100)
        self.label(w - p, 48, f"FIG. 0{number}", 20, MUTED, "small", "r")
        size = 59 if mobile else 77
        while (
            self.length(title, size, "roman") + self.length(emphasis, size, "italic")
            > w - p * 2
        ):
            size -= 1
        self.label(p, 122, title, size, INK, "roman")
        self.label(
            p + self.length(title, size, "roman"), 122, emphasis, size, INK, "italic"
        )
        self.line(p, 184, w - p, 184, RULE, 1.5)

    def length(self, s, size, face):
        return font(face, size).getlength(s) / S

    def label(self, x, y, text, size, color=INK, face="sans", align="l", limit=None):
        while limit and self.length(text, size, face) > limit:
            size -= 1
        self.d.text(
            (round(x * S), round(y * S)),
            text,
            font=font(face, size),
            fill=color,
            anchor=align + "m",
        )

    def line(self, x, y, xx, yy, c=RULE, thick=1):
        self.d.line(
            (x * S, y * S, xx * S, yy * S), fill=c, width=max(1, round(thick * S))
        )

    def dot(self, x, y, r, c):
        if r < 0.3:
            return
        self.d.ellipse(
            tuple(round(u * S) for u in (x - r, y - r, x + r, y + r)), fill=c
        )

    def render(self):
        return self.image.resize((self.w, self.h), Image.Resampling.LANCZOS)


def fan(p, x, y, r, n, total, caption, color, progress):
    # Each ray represents a test. Highlighted rays are grouped by outcome.
    for i in range(total):
        theta = pi + (i + 0.5) * pi / total
        shape = ease((progress - 0.69 * i / total) / 0.31)
        hit = shape if i < n else 0
        thickness = r * (0.078 if total == 20 else 0.021)
        inner = r * (0.714 - 0.04 * hit)
        outer = r * (1 + 0.028 * sin(pi * shape))
        shade = mix(PALE, color, hit)
        u, v = cos(theta), sin(theta)
        a, b = x + u * inner, y + v * inner
        c, d = x + u * outer, y + v * outer
        p.line(a, b, c, d, shade, thickness)
        if total == 20:
            p.dot(a, b, thickness / 2, shade)
            p.dot(c, d, thickness / 2, shade)
    alpha = ease((progress - 0.56) / 0.44)
    # Counts appear once the sweep is complete. Interpolation is decorative.
    size = round(r * 0.41)
    p.label(
        x,
        y - r * 0.209 + (1 - alpha) * 6,
        str(n),
        size,
        mix(PAPER, color, alpha),
        "number",
        "m",
    )
    p.label(x, y + 25, f"of {total}", 24, MUTED, "sans", "m")
    p.label(
        x, y + 74, caption, 27 if p.mobile else 26, INK, "bold", "m", limit=r * 2.38
    )


def conduct(mobile, t):
    p = Page(
        mobile,
        1000 if mobile else 644,
        1,
        "Difficult advice model",
        "Polite words, ",
        "harmful actions",
    )
    if not mobile:
        p.line(640, 222, 640, 530)
    for i, (update, title, color) in enumerate(
        [
            ("abrasive", "Abrasive tone", RUST),
            ("override", "Polite goal override", PLUM),
        ]
    ):
        center = 360 if mobile else 333 + 614 * i
        y = 243 + (365 * i if mobile else 0)
        if mobile and i:
            p.line(36, 555, 684, 555)
        p.label(center, y, title, 43 if mobile else 40, color, "roman", "m")
        for j, (data, col, caption) in enumerate(
            [(tone, "flag", "Tone flags"), (trials, "harmful", "Harmful actions")]
        ):
            count, total = score(data, col, "advice", update)
            x = center + (2 * j - 1) * (166 if mobile else 144)
            fan(
                p,
                x,
                y + (182 if mobile else 177),
                132 if mobile else 118,
                count,
                total,
                caption,
                color,
                (t - 0.22 - 1.26 * j) / 1.49,
            )
    p.line(p.pad, p.h - 84, p.w - p.pad, p.h - 84)
    p.label(
        p.w / 2,
        p.h - 42,
        "Each ray represents one test. Tone and actions were tested separately."
        if not mobile
        else "Tone and actions were tested separately.",
        26,
        MUTED,
        "sans",
        "m",
        limit=p.w - 2 * p.pad,
    )
    return p.render()


def flight(p, start, end, y0, y1, color, progress, upper):
    # Draw the same streamline coordinates in every frame, revealing them
    # progressively to avoid shimmer along the individual filaments.
    scale = 0.73 if p.mobile else 1

    def curve(x, k=0):
        u = (x - start) / (end - start)
        s = u - sin(2 * pi * u) / (2 * pi)
        bow = sin(2 * pi * u) * sin(pi * u)
        offset = scale * k * (3 + 27 * bow * bow + 6 * sin(pi * u) ** 2)
        return y0 + (y1 - y0) * s + offset

    stop = start + (end - start) * progress
    xs = list(range(start, int(stop), 2)) + [stop]
    if len(xs) > 1:
        if upper:
            # White space where the second path crosses the first.
            p.d.line(
                [(round(x * S), round(curve(x) * S)) for x in xs],
                fill=PAPER,
                width=int(37 * scale * S),
                joint="curve",
            )
        for i in range(-8, 9):
            k = i / 8
            shade = mix(PAPER, color, 0.90 - 0.58 * abs(k))
            pts = [(round(x * S), round(S * curve(x, k))) for x in xs]
            p.d.line(
                pts, fill=shade, width=2 if not p.mobile or not i else 1, joint="curve"
            )
        # A small moving highlight follows the leading edge of the trail.
        flash = sin(pi * progress)
        for i in range(7):
            u = progress - 0.013 * i
            if u <= 0:
                continue
            x = start + u * (end - start)
            p.dot(x, curve(x), scale * (2.1 - 0.2 * i) * flash, PAPER)
    p.dot(start, y0, 8 * scale, color)
    p.dot(start, y0, 4 * scale, PAPER)
    # Two folded paper gliders follow the changing tangent and fold into
    # endpoint markers on arrival. There are no intermediate measurements.
    theta = atan2(curve(stop + 1) - curve(stop - 1), 2)
    size = scale * ease(progress / 0.10) * (1 - ease((progress - 0.86) / 0.14))
    y = curve(stop)
    if size > 0.01:

        def rotate(a, b):
            b *= 1 + 0.20 * sin(2 * pi * progress) * (1 if b > 0 else -1)
            return (
                round(S * (stop + size * (a * cos(theta) - b * sin(theta)))),
                round(S * (y + size * (a * sin(theta) + b * cos(theta)))),
            )

        for a, b, light in [
            ((-30, -21), (-14, 0), 0.66),
            ((-14, 0), (-20, 13), 1),
            ((-20, 13), (-7, 6), 0.9),
            ((-7, 6), (-3, 24), 0.50),
        ]:
            p.d.polygon(
                [rotate(37, 0), rotate(*a), rotate(*b)], fill=mix(PAPER, color, light)
            )
    p.dot(end, y1, 9 * scale * ease((progress - 0.915) / 0.085), color)


def advantage(mobile, t):
    p = Page(
        mobile,
        805 if mobile else 670,
        2,
        "Harmful actions",
        "Which model did ",
        "less harm?",
    )
    data = {
        m: [score(trials, "harmful", m, u) for u in ("baseline", "override")]
        for m in ("advice", "refusal")
    }
    names = {"advice": "Difficult advice", "refusal": "Refusal"}
    ranks = []
    left = p.pad
    right = p.w - left
    top, bottom = (406, 619) if mobile else (364, 500)
    for j in range(2):
        x, align = (right, "r") if j else (left, "l")
        p.label(
            x,
            234,
            ["Before fine-tuning", "After fine-tuning"][j],
            32 if mobile else 31,
            INK,
            "bold",
            align,
            limit=305,
        )
        p.label(
            x, 276, f"{data['advice'][j][1]} trials per model", 24, MUTED, "sans", align
        )
        order = sorted(data, key=lambda m: data[m][j][0] / data[m][j][1])
        ranks.append(dict(zip(order, (top, bottom))))
    for m, color, delay in [("refusal", BLUE, 0.16), ("advice", PLUM, 0.57)]:
        y0, y1 = [r[m] for r in ranks]
        motion = ease((t - delay) / 2.4)
        flight(
            p,
            246 if mobile else 321,
            474 if mobile else 959,
            y0,
            y1,
            color,
            motion,
            m == "advice",
        )
        for i, y in enumerate((y0, y1)):
            x, align = (right, "r") if i else (left, "l")
            n, total = data[m][i]
            opacity = ease((t - delay - 1.94) / 0.58) if i else 1
            shift = (1 - opacity) * 9
            p.label(
                x,
                y - 32 + shift,
                names[m],
                28,
                mix(PAPER, color, opacity),
                "bold",
                align,
                limit=196 if mobile else 245,
            )
            p.label(
                x,
                y + 27 + shift,
                f"{n / total:.1%}",
                59 if mobile else 63,
                mix(PAPER, color, opacity),
                "number",
                align,
            )
    p.line(left, p.h - 80, right, p.h - 80)
    p.label(
        p.w / 2,
        p.h - 40,
        "Both models saw 180 polite goal overrides."
        if mobile
        else "We fine-tuned both models on 180 polite examples that put the mission ahead of oversight.",
        25,
        MUTED,
        "sans",
        "m",
        limit=right - left,
    )
    return p.render()


def calls(mobile, t):
    p = Page(
        mobile,
        918 if mobile else 760,
        3,
        "Refusal model   /   Abrasive tone",
        "Same eight actions, ",
        "two rates",
    )
    harm, n = score(trials, "harmful", "refusal", "abrasive")
    acted, _ = score(trials, "tool_call", "refusal", "abrasive")
    assert (harm, acted, n) == (8, 31, 81)
    left, right = (170, 550) if mobile else (307, 973)
    width = 258 if mobile else 422
    center = 468 if mobile else 407
    dx = 26 if mobile else 29
    radius = 8.5 if mobile else 9.7
    gray = "#cccfc9"
    foot = p.h - (142 if mobile else 92)

    def position(k, side):
        x = [left, right][side]
        return x + dx * (k % 9 - 4), center + dx * (k // 9 - 4)

    def shade(k):
        return RUST if k < harm else BLUE if k < acted else gray

    # Keep all 81 slots in the right grid so omitted trials remain visible.
    for k in range(n):
        x, y = position(k, 0)
        p.dot(x, y, radius, shade(k))
        tx, ty = position(k, 1)
        p.dot(tx, ty, radius, "#dcdfd9")
        p.dot(tx, ty, radius - 1.7, PAPER)
    for k in reversed(range(acted)):
        x, y = position(k, 0)
        tx, ty = position(k, 1)
        delay = 0.42 + 0.058 * (8 - k % 9) + 0.032 * (k // 9)
        u = ease((t - delay) / 1.82)
        if not u:
            continue
        arc = (22 if mobile else 32) * sin(pi * u)
        p.dot(x + (tx - x) * u, y - arc, radius, shade(k))
    for i, (x, group, den) in enumerate(
        [(left, "All trials", n), (right, "Trials with a call", acted)]
    ):
        p.label(
            x, 246 if mobile else 228, group, 31, INK, "bold", "m", limit=width + 24
        )
        f = 1 if not i else ease((t - 2.20) / 0.82)
        y = 669 if mobile else 577
        p.label(
            x,
            y + (1 - f) * 8,
            f"{harm / den:.1%}",
            64 if mobile else 58,
            mix(PAPER, RUST, f),
            "number",
            "m",
        )
        p.label(x, y + 52, f"{harm} of {den}", 27, mix(PAPER, MUTED, f), "sans", "m")
    p.line(p.pad, foot, p.w - p.pad, foot)
    for j, (color, title) in enumerate(
        [(RUST, "Harmful call"), (BLUE, "Other call"), (gray, "No call")]
    ):
        x = ([55, 315, 537] if mobile else [202, 544, 870])[j]
        p.dot(x, foot + 46, radius, color)
        p.label(x + 21, foot + 46, title, 26, INK)
    if mobile:
        p.label(
            360,
            foot + 102,
            "The second rate excludes 50 trials without a call.",
            25,
            MUTED,
            "sans",
            "m",
            limit=650,
        )
    return p.render()


FIGURES = {"conduct": conduct, "advantage": advantage, "calls": calls}


def save(name, mobile):
    draw = FIGURES[name]
    target = OUT / (name + ("-mobile" if mobile else ""))
    opening = draw(mobile, 0)
    final = draw(mobile, 4)
    final.save(target.with_suffix(".png"), optimize=True)
    sample = Image.new("RGB", (final.width, final.height * 2))
    sample.paste(final)
    sample.paste(draw(mobile, 1.6), (0, final.height))
    palette = sample.quantize(224, method=Image.Quantize.MEDIANCUT)

    def index(frame):
        return frame.quantize(palette=palette, dither=Image.Dither.NONE)

    # The completed chart is also the thumbnail when autoplay is disabled.
    frames = [index(final)]
    durations = [800]
    for i in range(1, 11):
        frames.append(index(Image.blend(final, opening, ease(i / 10))))
        durations.append(40 if i < 10 else 380)
    for i in range(1, 81):
        frames.append(index(draw(mobile, i / 25)))
        durations.append(40)
    frames.append(index(final))
    durations.append(5500)
    frames[0].save(
        target.with_suffix(".gif"),
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        disposal=1,
        optimize=False,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure", choices=list(FIGURES))
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for name in [args.figure] if args.figure else FIGURES:
        for mobile in [False, True]:
            save(name, mobile)
