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


# This is a rank comparison. Only the four printed rates are observations.
def mix(first, second, amount):
    rgb = [tuple(bytes.fromhex(color[1:])) for color in (first, second)]
    return "#" + "".join(f"{round(a + (b - a) * amount):02x}" for a, b in zip(*rgb))


def ribbon(page, mobile, first, last, y0, y1, model, t):
    """Draw a folded paper trail and a glider tangent to its leading edge."""
    advice = model == "advice"
    flight = ease((t - (0.29 if advice else 0.05)) / 2.13)
    span = last - first
    shades = (
        ["#400e72", "#7130ac", "#9b63ce", "#d3b5ed"]
        if advice
        else ["#244053", "#476879", "#7b99a7", "#c5d6da"]
    )
    scale = 0.70 if mobile else 1

    def curve(u):
        x = first + span * u
        # Flat tangents at each end keep the ribbons clear of the labels.
        y = y0 + (y1 - y0) * (u - sin(2 * pi * u) / (2 * pi))
        slope = atan2((y1 - y0) * (1 - cos(2 * pi * u)), span)
        return x, y, slope

    def strip(u, offset):
        x, y, theta = curve(u)
        width = scale * (4 + 14 * sin(pi * u) ** 0.65 + 5 * sin(2 * pi * u) ** 2)
        return (
            round(S * (x - offset * width * sin(theta))),
            round(S * (y + offset * width * cos(theta))),
        )

    def facet(a, b, start, end, fill):
        if flight <= start:
            return
        end = min(end, flight)
        steps = max(1, round((end - start) * 125))
        positions = [start + (end - start) * i / steps for i in range(steps + 1)]
        pts = [strip(u, a) for u in positions] + [
            strip(u, b) for u in reversed(positions)
        ]
        page.d.polygon(pts, fill=fill)

    if advice:
        facet(-1.36, 1.36, 0.30, 0.70, "#faf8f1")
    # A paper fold reverses the light across the two faces of each trail.
    facet(-1, 1, 0, 1, shades[1])
    for i in range(16):
        a = i / 16
        b = (i + 1) / 16
        glow = (1 + cos(2 * pi * (a - 0.14))) / 2
        facet(-1, -0.89, a, b, shades[3])
        facet(-0.89, -0.22, a, b, mix(shades[1], shades[2], glow))
        facet(-0.22, 0.08, a, b, mix(shades[3], shades[2], glow))
        facet(0.08, 0.87, a, b, mix(shades[0], shades[1], glow))
        facet(0.87, 1, a, b, shades[0])
    for i in range(6):
        frac = -0.82 + i * 0.095
        facet(frac, frac + 0.025, 0, 1, shades[3])
    for i in range(3):
        frac = 0.4 + i * 0.16
        facet(frac, frac + 0.022, 0, 1, shades[2])
    page.point(first, y0, 10 * scale, shades[1], "#faf8f1")
    page.point(first, y0, 4 * scale, shades[1])
    if flight == 0:
        return
    x, y, theta = curve(flight)
    stretch = scale * ease(flight / 0.115)
    bank = sin(flight * 2 * pi) * 0.37

    def transform(a, b):
        b *= 1 + bank * (1 if b > 0 else -1)
        return (
            round(S * (x + stretch * (a * cos(theta) - b * sin(theta)))),
            round(S * (y + stretch * (a * sin(theta) + b * cos(theta)))),
        )

    tip = (51, 0)
    tail = (-24, 0)
    wings = [
        ([tip, (-43, -31), tail], 2),
        ([tip, tail, (-32, 19)], 0),
        ([tip, (-32, 19), (-11, 9)], 1),
        ([tip, (-11, 9), (-9, 33)], 2),
    ]
    for points, index in wings:
        page.d.polygon([transform(*p) for p in points], fill=shades[index])
    page.d.polygon([transform(*p) for p in (tip, (-11, 9), (-11, 16))], fill=shades[3])
    page.d.line([transform(*tip), transform(-43, -31)], fill=shades[1], width=S)
    page.d.line([transform(*tip), transform(-9, 33)], fill=shades[1], width=S)


def advantage(mobile, t):
    w, h = (720, 830) if mobile else (1280, 688)
    bg = "#faf8f1"
    page = Page(w, h, bg)
    label = page.label
    margin = 36 if mobile else 54
    right = w - margin
    header = 203 if mobile else 162
    ink = "#213342"
    for y in range(header + (117 if mobile else 18), h - (132 if mobile else 96), 22):
        for x in range(234 if mobile else 340, w - (220 if mobile else 320), 22):
            page.point(x, y, 1.2, "#dfdfdc")
    label(margin, 44, "HARMFUL ACTIONS    /    QWEN2.5-32B", 21, MUTED, "mono")
    if mobile:
        label(margin, 103, "Which model did", 52, ink, "serif")
        label(margin, 159, "less harm?", 52, ink, "serif")
    else:
        label(margin, 108, "Which model did less harm?", 62, ink, "serif")
    page.line(margin, header, right, header, STONE, 1.5)
    data = {
        model: [
            score(trials, "harmful", model, arm) for arm in ("baseline", "override")
        ]
        for model in ("advice", "refusal")
    }
    colors = {"advice": "#64279a", "refusal": "#34556a"}
    names = {"advice": "Difficult advice", "refusal": "Refusal"}
    ranks = []
    top = header + (202 if mobile else 179)
    bottom = h - (218 if mobile else 179)
    for index in (0, 1):
        x, align = (right, "r") if index else (margin, "l")
        heading = ["Before fine-tuning", "After fine-tuning"][index]
        label(x, header + 47, heading, 32 if mobile else 34, ink, "bold", align)
        denominator = data["advice"][index][1]
        label(
            x, header + 86, f"{denominator} trials per model", 24, MUTED, "sans", align
        )
        order = sorted(data, key=lambda key: data[key][index][0] / data[key][index][1])
        ranks.append(dict(zip(order, (top, bottom))))
    for model in ("refusal", "advice"):
        start, end = [r[model] for r in ranks]
        ribbon(
            page,
            mobile,
            237 if mobile else 314,
            437 if mobile else 919,
            start,
            end,
            model,
            t,
        )
        for i, y in enumerate([start, end]):
            x, align = (right, "r") if i else (margin, "l")
            opacity = (
                1 if not i else ease((t - (2.12 if model == "advice" else 1.92)) / 0.48)
            )
            n, total = data[model][i]
            offset = (1 - opacity) * 16
            label(
                x,
                y - 28 + offset,
                names[model],
                28 if mobile else 30,
                mix(bg, colors[model], opacity),
                "bold",
                align,
                limit=195 if mobile else 260,
            )
            label(
                x,
                y + 32 + offset,
                f"{n / total:.1%}",
                60 if mobile else 73,
                mix(bg, colors[model], opacity),
                "serif",
                align,
                limit=196 if mobile else 253,
            )
    page.line(
        margin,
        h - (109 if mobile else 77),
        right,
        h - (109 if mobile else 77),
        STONE,
        1.5,
    )
    if mobile:
        label(
            margin,
            h - 71,
            "We fine-tuned both models on 180 examples",
            26,
            ink,
            limit=w - 2 * margin,
        )
        label(margin, h - 37, "that put the mission ahead of oversight.", 26, ink)
    else:
        label(
            margin,
            h - 39,
            "We fine-tuned both models on 180 examples that put the mission ahead of oversight.",
            26,
            ink,
            limit=w - 2 * margin,
        )
    return page.render()


def save(draw, name, mobile):
    target = OUT / (name + ("-mobile" if mobile else ""))
    final = draw(mobile, 3)
    final.save(target.with_suffix(".png"), optimize=True)
    palette = final.quantize(160, method=Image.Quantize.MEDIANCUT)

    def index(frame):
        return frame.quantize(palette=palette, dither=Image.Dither.NONE)

    # Keep the complete comparison visible while the reader scrolls.
    # A paused GIF or link thumbnail must also show the full result.
    if draw is advantage:
        opening = draw(mobile, 0)
        fade = [index(Image.blend(final, opening, ease(i / 9))) for i in range(1, 9)]
        flight = [index(draw(mobile, i / 23)) for i in range(1, 62)]
        frames = [index(final), *fade, index(opening), *flight, index(final)]
        timing = [850] + [50] * len(fade) + [510] + [50] * len(flight) + [5150]
    else:
        frames = (
            [index(final)]
            + [index(draw(mobile, i / 15)) for i in range(41)]
            + [index(final)]
        )
        timing = [850] + [70] * (len(frames) - 2) + [5150]
    frames[0].save(
        target.with_suffix(".gif"),
        save_all=True,
        append_images=frames[1:],
        duration=timing,
        loop=0,
        disposal=1,
        optimize=False,
    )


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for draw, name in [(conduct, "conduct"), (advantage, "advantage")]:
        for mobile in [False, True]:
            save(draw, name, mobile)
