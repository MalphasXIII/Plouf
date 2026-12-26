"""Draws the README's figures, docs/images/*.svg: python3 dev/tools/readme_figures.py

Every number comes from docs/performance.md, docs/decodage.md, the public papers or
docs/images/match-0.5.5.json. A figure whose values are made up to explain says so in it.
"""

import json
import math
import re
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs/images"
DUELS = json.loads((OUT / "match-0.5.5.json").read_text())["duels"]
MARK = re.search(
    r"<path.*/>",
    (ROOT / "app/AppIcon.icon/Assets/mark.svg").read_text(),
).group(0)
W = 1200
BG, PANEL, LINE, OFF = "#0d0d0d", "#141414", "#3a3a3a", "#262626"
GOLD, DEEP, WHITE, SOFT, GRAY = "#f2b93b", "#8a681f", "#f2f2f2", "#b8b8b8", "#8c8c8c"
SANS = "-apple-system,BlinkMacSystemFont,'Segoe UI',Helvetica,Arial,sans-serif"
MONO = "ui-monospace,SFMono-Regular,Menlo,Consolas,monospace"


def fmt(value, digits=1, sign=False):
    """`value` rounded half up, with a real minus sign."""
    scale = 10**digits
    value = math.copysign(math.floor(abs(value) * scale + 0.5 + 1e-9) / scale, value)
    return f"{value:{'+' if sign else ''},.{digits}f}".replace("-", "−")


def text(
    x, y, words, size=16, color=SOFT, anchor="start", weight=400, mono=False, more=""
):
    font = f' font-family="{MONO}"' if mono else ""
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{color}" text-anchor="{anchor}" '
        f'font-weight="{weight}"{font} {more}>{escape(words)}</text>'
    )


def rect(x, y, w, h, color, r=2, more=""):
    return f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{r}" fill="{color}" {more}/>'


def line(x1, y1, x2, y2, color=LINE, width=1, more=""):
    return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{color}" stroke-width="{width}" {more}/>'


def arrow(x1, y1, x2, y2, color=GOLD):
    return line(x1, y1, x2, y2, color, 2, 'marker-end="url(#tip)" class="flow"')


def panel(x, y, w, h, title="", note=""):
    """A frame with its title set in its top edge, as the app draws its own."""
    out = [
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="9" fill="{PANEL}" stroke="{LINE}"/>'
    ]
    if title:
        out.append(rect(x + 16, y - 10, len(title) * 8.5 + 14, 20, BG, 0))
        out.append(text(x + 23, y + 6, title, 17, GOLD, weight=700))
    if note:
        out.append(
            rect(x + w - 24 - len(note) * 8.0, y - 10, len(note) * 8.0 + 10, 20, BG, 0)
        )
        out.append(text(x + w - 19, y + 5, note, 13, GRAY, "end", mono=True))
    return "".join(out)


def save(name, height, title, body):
    (OUT / f"{name}.svg").write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {height}" width="{W}" height="{height}" '
        f'font-family="{SANS}" role="img" aria-label="{escape(title, quote=True)}"><title>{escape(title)}</title>'
        "<defs>"
        f'<marker id="tip" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto">'
        f'<path d="M0 0L8 4L0 8z" fill="{GOLD}"/></marker>'
        f'<linearGradient id="gold" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#ffd672"/>'
        f'<stop offset="1" stop-color="#d1931a"/></linearGradient>'
        f'<radialGradient id="glow"><stop offset="0" stop-color="{GOLD}" stop-opacity=".26"/>'
        f'<stop offset="1" stop-color="{GOLD}" stop-opacity="0"/></radialGradient></defs>'
        "<style>@media (prefers-reduced-motion:no-preference){"
        ".flow{stroke-dasharray:7 5;animation:flow 1s linear infinite}@keyframes flow{to{stroke-dashoffset:-12}}"
        ".beat{animation:beat 4.8s ease-in-out infinite}@keyframes beat{0%,100%{opacity:1}50%{opacity:.45}}}</style>"
        f'<rect width="{W}" height="{height}" rx="18" fill="{BG}"/>{body}</svg>\n'
    )


def heading(title, note):
    return text(44, 58, title, 30, WHITE, weight=750) + text(44, 88, note, 16, GRAY)


def gauss(x0, x1, scale, mean, low, high, base, height, color=GOLD):
    """A bell for an estimate: its middle, and its 95 % range as 1.96 sigma each side."""
    sigma, points = (high - low) / 3.92, []
    for i in range(121):
        value = scale[0] + (scale[1] - scale[0]) * i / 120
        x = x0 + (x1 - x0) * i / 120
        points.append(
            f"{x:.1f},{base - height * math.exp(-(((value - mean) / sigma) ** 2) / 2):.1f}"
        )
    middle = x0 + (x1 - x0) * (mean - scale[0]) / (scale[1] - scale[0])
    return (
        f'<polygon points="{x0},{base} {" ".join(points)} {x1},{base}" fill="{color}" fill-opacity=".28" stroke="{color}" stroke-width="2"/>'
        + line(middle, base, middle, base - height, color, 2)
    )


# ---------------------------------------------------------------- hero

LETTERS = {
    "P": "11110 10001 10001 11110 10000 10000 10000",
    "L": "10000 10000 10000 10000 10000 10000 11111",
    "O": "01110 10001 10001 10001 10001 10001 01110",
    "U": "10001 10001 10001 10001 10001 10001 01110",
    "F": "11111 10000 10000 11110 10000 10000 10000",
}


def hero():
    b = ['<ellipse cx="960" cy="170" rx="420" ry="260" fill="url(#glow)"/>']
    x, step = 60, 23
    for order, letter in enumerate("PLOUF"):
        for row, bits in enumerate(LETTERS[letter].split()):
            for column, bit in enumerate(bits):
                delay = f'class="beat" style="animation-delay:{-(order * 5 + column) * 0.09 - row * 0.05:.2f}s"'
                b.append(
                    rect(
                        x + column * step,
                        62 + row * step,
                        19,
                        19,
                        "url(#gold)" if bit == "1" else "#171717",
                        3,
                        delay if bit == "1" else "",
                    )
                )
        x += 5 * step + 19
    b.append(
        f'<g transform="translate(758 -14) scale(.3)" shape-rendering="crispEdges">{MARK}</g>'
    )
    b.append(
        text(
            62,
            262,
            "Parallel Lookahead Optimization Using Fusion",
            21,
            WHITE,
            weight=600,
        )
    )
    b.append(
        text(
            62,
            290,
            "The big model always has the last word. Plouf whispers the next ones.",
            17,
            GRAY,
        )
    )
    tiles = [
        ("95.1", "tok/s", "average over 200 answers"),
        ("+15.8%", "", "vs. Splash 1.9.1"),
        ("183/200", "", "duels won"),
        ("35B", "", "parameters, on a Mac mini"),
    ]
    for i, (number, unit, note) in enumerate(tiles):
        left = 60 + i * 272
        b.append(panel(left, 322, 256, 104))
        b.append(text(left + 20, 374, number, 40, GOLD, weight=750, mono=True))
        if unit:
            b.append(text(left + 126, 374, unit, 17, SOFT))
        b.append(text(left + 20, 404, note, 15, SOFT))
    base, top = 560, max(max(d) for d in DUELS)
    for i, (_, speed) in enumerate(DUELS):
        dots = round(speed / top * 16)
        for dot in range(dots):
            b.append(
                rect(
                    60 + i * 5.36,
                    base - dot * 6,
                    3.6,
                    4,
                    GOLD if dot == dots - 1 else DEEP,
                    1,
                    "" if dot == dots - 1 else 'opacity=".62"',
                )
            )
    b.append(
        text(
            60,
            588,
            f"One column per answer in the match: {fmt(min(d[1] for d in DUELS), 0)} to {fmt(top, 0)} tok/s",
            14,
            GRAY,
        )
    )
    b.append(
        text(1140, 588, "M6 Mac mini · 32 GB · Qwen4-35B-A3B oQ3h", 14, GRAY, "end")
    )
    save("hero", 612, "Plouf: 95.1 tok/s, 15.8% faster than Splash 1.9.1", "".join(b))


# ---------------------------------------------------------------- the match


def match():
    b = [
        heading(
            "The match: Plouf vs. Splash 1.9.1",
            "Writing speed in tok/s, longer is better. 50 fresh prompts, 4 draws each, temperature 1.",
        )
    ]
    rows = [
        ("Overall", 95.1, 81.8),
        ("French", 93.0, 79.6),
        ("English", 97.3, 84.2),
        ("Thinking on", 98.3, 87.1),
        ("Thinking off", 91.3, 75.9),
    ]
    b.append(panel(44, 126, 690, 424, "Speed", "tok/s"))
    b.append(
        rect(70, 152, 12, 12, GOLD)
        + text(90, 163, "Plouf 0.5.5", 15, WHITE)
        + rect(200, 152, 12, 12, "#777777")
        + text(220, 163, "Splash 1.9.1 (reference)", 15, SOFT)
    )
    for i, (name, ours, theirs) in enumerate(rows):
        y = 190 + i * 70
        b.append(
            text(
                70,
                y + 28,
                name,
                17,
                WHITE if i == 0 else SOFT,
                weight=700 if i == 0 else 400,
            )
        )
        for value, color, top, ink in (
            (ours, "url(#gold)", y, WHITE),
            (theirs, "#777777", y + 25, SOFT),
        ):
            b.append(
                rect(205, top, value * 4.4, 21, color, 3)
                + text(
                    205 + value * 4.4 + 10,
                    top + 16,
                    fmt(value),
                    16,
                    ink,
                    weight=700,
                    mono=True,
                )
            )
    b.append(panel(758, 126, 398, 424, "Plouf's lead", "95% CI"))
    b.append(text(957, 208, "+15.8%", 60, GOLD, "middle", 800, True))
    b.append(text(957, 240, "between +13.9 and +17.7%", 17, SOFT, "middle"))
    b.append(gauss(790, 1126, (0, 20), 15.8, 13.9, 17.7, 420, 140))
    b.append(line(790, 420, 1126, 420, GRAY))
    for tick in range(0, 21, 5):
        x = 790 + tick * 16.8
        b.append(
            line(x, 420, x, 426, GRAY)
            + text(x, 445, f"{'+' if tick else ''}{tick}%", 13, GRAY, "middle")
        )
    b.append(
        text(
            790,
            478,
            "0 = Splash's speed. Right = Plouf is faster.",
            14,
            GRAY,
        )
    )
    b.append(
        text(790, 502, "The bell shows how sure we are of the average,", 14, GRAY)
        + text(790, 522, "not the spread from one text to the next.", 14, GRAY)
    )
    save(
        "match",
        580,
        "Speed of Plouf 0.5.5 and Splash 1.9.1, by language and mode",
        "".join(b),
    )


def duels():
    b = [
        heading(
            "200 duels, one dot each",
            "Same prompt, same seed, both engines. Above the diagonal, Plouf wins.",
        )
    ]
    b.append(panel(44, 126, 560, 520, "Duel by duel", "tok/s"))
    low, high = 50, 150

    def X(v):
        return 110 + (v - low) / (high - low) * 460

    def Y(v):
        return 596 - (v - low) / (high - low) * 440

    b.append(
        f'<polygon points="{X(low)},{Y(low)} {X(high)},{Y(high)} {X(low)},{Y(high)}" fill="{GOLD}" fill-opacity=".05"/>'
    )
    for tick in range(60, 150, 20):
        b.append(
            line(X(tick), Y(low), X(tick), Y(high), "#222222")
            + line(X(low), Y(tick), X(high), Y(tick), "#222222")
        )
        b.append(
            text(X(tick), Y(low) + 18, str(tick), 13, GRAY, "middle")
            + text(X(low) - 8, Y(tick) + 5, str(tick), 13, GRAY, "end")
        )
    b.append(
        line(X(low), Y(low), X(high), Y(high), SOFT, 1.5, 'stroke-dasharray="6 5"')
    )
    inside = [(a, c) for a, c in DUELS if low <= a <= high and low <= c <= high]
    assert len(inside) == len(DUELS), "a duel falls outside the axes"
    for theirs, ours in DUELS:
        won = ours > theirs
        b.append(
            f'<circle cx="{X(theirs):.1f}" cy="{Y(ours):.1f}" r="5" fill="{GOLD if won else BG}" fill-opacity="{0.8 if won else 1}" stroke="{BG if won else WHITE}" stroke-width="{1 if won else 1.6}"/>'
        )
    b.append(
        text(X(high), Y(low) + 38, "Splash 1.9.1 →", 14, SOFT, "end")
        + text(X(low) + 8, Y(high) + 14, "↑ Plouf", 14, GOLD, weight=700)
    )
    gains = sorted(100 * (ours / theirs - 1) for theirs, ours in DUELS)
    b.append(panel(628, 126, 528, 520, "Spread of the lead", "number of duels"))
    counts = {}
    for gain in gains:
        counts[math.floor(gain / 5)] = counts.get(math.floor(gain / 5), 0) + 1
    first, last = min(counts), max(counts)
    width, tall = 468 / (last - first + 1), max(counts.values())
    unit = 270 / tall
    for bin_ in range(first, last + 1):
        x = 658 + (bin_ - first) * width
        for n in range(counts.get(bin_, 0)):
            b.append(
                rect(
                    x + 1.5,
                    500 - (n + 1) * unit,
                    width - 3,
                    unit - 1.6,
                    GOLD if bin_ >= 0 else SOFT,
                    1,
                )
            )
        if counts.get(bin_):
            b.append(
                text(
                    x + width / 2,
                    500 - counts[bin_] * unit - 8,
                    str(counts[bin_]),
                    13,
                    SOFT,
                    "middle",
                    mono=True,
                )
            )
        if bin_ % 2 == 0:
            b.append(
                text(
                    x,
                    520,
                    f"{bin_ * 5:+d}".replace("-", "−") if bin_ else "0",
                    13,
                    GRAY,
                    "middle",
                )
            )
    zero = 658 - first * width
    b.append(line(658, 500, 1126, 500, GRAY) + line(zero, 176, zero, 506, WHITE, 1.5))
    b.append(
        text(
            892,
            542,
            "Plouf's lead in %, right of 0 = Plouf is faster",
            14,
            GRAY,
            "middle",
        )
    )
    for i, (value, note, color) in enumerate(
        (
            ("−3.1%", "1 duel in 20 is worse", SOFT),
            ("+16.0%", "the middle duel", GOLD),
            ("+37.5%", "1 in 20 is better", SOFT),
        )
    ):
        x = 736 + i * 156
        b.append(
            text(x, 588, value, 24, color, "middle", 750, True)
            + text(x, 612, note, 13, GRAY, "middle")
        )
    won = sum(ours > theirs for theirs, ours in DUELS)
    assert won == 183 and len(DUELS) == 200
    b.append(
        text(44, 682, "● 183 won", 16, GOLD, weight=700)
        + text(168, 682, "○ 17 lost", 16, WHITE, weight=700)
        + text(280, 682, "Plouf 0.5.5 vs. Splash 1.9.1, 26 December 2026.", 15, GRAY)
    )
    save("duels", 706, "200 duels between Plouf and Splash: 183 won", "".join(b))


# ---------------------------------------------------------------- how it works


def cycle():
    b = [
        heading(
            "One cycle: several words for the price of one read",
            "Reading the big model's weights costs nearly everything. So check several words on every pass.",
        )
    ]
    words = [
        ("you", 96, 1),
        ("can", 91, 1),
        ("see", 88, 1),
        ("the", 74, 1),
        ("rings of", 70, 1),
        ("Jupiter", 31, 0),
        (".", 22, 0),
    ]
    b.append(panel(44, 126, 1112, 128, "1 · Guess", "MTP + DFlash2"))
    b.append(
        text(68, 178, "Already written", 14, GRAY)
        + text(68, 208, "“Tonight,", 20, WHITE, weight=600)
    )
    x, places = 262, []
    for i, (word, chance, _) in enumerate(words):
        w = max(74, len(word) * 13 + 34)
        b.append(
            f'<g class="beat" style="animation-delay:{i * 0.35 - 4.8:.2f}s"><rect x="{x}" y="158" width="{w}" height="46" rx="8" fill="#201a0c" stroke="{GOLD}"/></g>'
        )
        b.append(
            text(x + w / 2, 188, word, 19, GOLD, "middle", 650)
            + text(x + w / 2, 226, f"{chance}%", 14, GRAY, "middle", mono=True)
        )
        places.append((x, w))
        x += w + 12
    b.append(
        rect(x, 158, 98, 46, BG, 8, f'stroke="{LINE}" stroke-dasharray="5 4"')
        + text(x + 49, 188, "with", 19, GRAY, "middle")
        + text(x + 49, 226, "6%, dropped", 14, GRAY, "middle", mono=True)
    )
    b.append(panel(44, 286, 1112, 122, "2 · Verify", "a single pass"))
    b.append(
        text(68, 338, "Qwen checks it all", 14, GRAY)
        + text(68, 366, "at once", 20, WHITE, weight=600)
    )
    for (left, w), (_, _, good) in zip(places, words):
        b.append(arrow(left + w / 2, 236, left + w / 2, 312, GOLD))
    b.append(
        f'<rect x="262" y="318" width="{x - 274}" height="60" rx="8" fill="url(#gold)"/>'
    )
    b.append(
        text(
            262 + (x - 274) / 2,
            355,
            "QWEN4 · 35 BILLION PARAMETERS",
            20,
            BG,
            "middle",
            800,
            True,
            'letter-spacing="2"',
        )
    )
    b.append(panel(44, 440, 1112, 128, "3 · Keep", "6 words in one go"))
    b.append(
        text(68, 492, "The model decides", 14, GRAY)
        + text(68, 520, "it has the last word", 20, WHITE, weight=600)
    )
    for (left, w), (word, _, good) in zip(places, words):
        if good:
            b.append(
                rect(left, 472, w, 46, GOLD, 8)
                + text(left + w / 2, 502, word, 19, BG, "middle", 700)
                + text(left + w / 2, 541, "kept", 14, GOLD, "middle")
            )
        elif word == "Jupiter":
            b.append(
                rect(left, 472, w, 46, WHITE, 8)
                + text(left + w / 2, 502, "Saturn", 19, BG, "middle", 700)
                + text(left + w / 2, 541, "corrected", 14, WHITE, "middle")
            )
        else:
            b.append(
                rect(left, 472, w, 46, BG, 8, f'stroke="{LINE}"')
                + text(left + w / 2, 502, word, 19, GRAY, "middle")
                + text(left + w / 2, 541, "thrown away", 14, GRAY, "middle")
            )
    b.append(
        text(
            44,
            604,
            "Sentence and percentages are an example. For real, over 192 answers of 0.5.4: 3.1 tokens a cycle, one cycle every 27 ms.",
            15,
            GRAY,
        )
    )
    save("cycle", 630, "A decoding cycle: guess, verify, keep", "".join(b))


def mohp():
    b = [
        heading(
            "MoHP · two fortune tellers beat one",
            "Mixture of Heterogeneous Predictors: the MTP layer and DFlash2 vote together on the first word of every cycle.",
        )
    ]
    flash = [("rings", 0.41), ("moons", 0.33), ("bands", 0.17), ("poles", 0.09)]
    mtp = [("rings", 0.52), ("poles", 0.20), ("moons", 0.18), ("bands", 0.10)]
    second = dict(mtp)
    mixed = {word: math.sqrt(p * second[word]) for word, p in flash}
    total = sum(mixed.values())
    mixed = sorted(
        ((word, p / total) for word, p in mixed.items()), key=lambda pair: -pair[1]
    )

    def votes(x, y, rows, color):
        for i, (word, p) in enumerate(rows):
            top = y + i * 31
            b.append(text(x, top + 15, word, 16, WHITE if i == 0 else SOFT))
            for square in range(20):
                b.append(
                    rect(
                        x + 84 + square * 8,
                        top + 4,
                        6,
                        13,
                        color if square < round(p * 20) else OFF,
                        1,
                    )
                )
            b.append(
                text(
                    x + 290,
                    top + 16,
                    f"{p * 100:.0f}%",
                    14,
                    WHITE if i == 0 else GRAY,
                    "end",
                    mono=True,
                )
            )

    b.append(panel(44, 132, 340, 178, "DFlash2", "the drafter"))
    votes(66, 164, flash, WHITE)
    b.append(panel(44, 344, 340, 178, "MTP", "a layer of Qwen"))
    votes(66, 376, mtp, SOFT)
    b.append(
        f'<path d="M388 220 C430 220 430 300 466 316" fill="none" stroke="{GOLD}" stroke-width="2" class="flow" marker-end="url(#tip)"/>'
    )
    b.append(
        f'<path d="M388 432 C430 432 430 352 466 336" fill="none" stroke="{GOLD}" stroke-width="2" class="flow" marker-end="url(#tip)"/>'
    )
    b.append(panel(472, 222, 340, 212, "The vote", "half and half"))
    votes(494, 256, mixed, GOLD)
    b.append(text(494, 412, "When both agree, the word climbs.", 14, GRAY))
    b.append(arrow(816, 328, 852, 328))
    b.append(panel(858, 132, 298, 390, "The rest", "DFlash2 alone"))
    for i, word in enumerate(
        ["rings", "of", "Saturn", "with", "a", "small", "telescope"]
    ):
        y = 160 + i * 49
        b.append(
            rect(884, y, 32, 32, GOLD if i == 0 else OFF, 6)
            + text(
                900, y + 22, str(i + 1), 16, BG if i == 0 else SOFT, "middle", 700, True
            )
        )
        b.append(
            text(
                932,
                y + 22,
                word,
                18,
                GOLD if i == 0 else SOFT,
                weight=700 if i == 0 else 400,
            )
        )
        if i == 0:
            b.append(text(1132, y + 21, "voted by both", 14, GOLD, "end"))
    b.append(
        panel(44, 566, 1112, 176, "What it buys", "throughput, right of 0 = better")
    )
    for i, (gain, low, high, name, note) in enumerate(
        (
            (
                5.93,
                2.92,
                9.48,
                "MTP on vs. off",
                "0.5.4, 48 pairs, 16 familiar prompts",
            ),
            (
                3.80,
                1.90,
                5.60,
                "MoHP vs. dynamic DFlash2",
                "160 pairs, 80 for confirmation",
            ),
        )
    ):
        x = 70 + i * 556
        b.append(
            text(x, 636, fmt(gain, 2, True) + "%", 36, GOLD, weight=800, mono=True)
            + text(x, 666, name, 16, WHITE, weight=600)
        )
        b.append(
            text(
                x,
                690,
                f"95% CI: {fmt(low, 1, True)} to {fmt(high, 1, True)}",
                14,
                SOFT,
            )
            + text(x, 712, note, 14, GRAY)
        )
        left, right = x + 280, x + 500
        b.append(
            gauss(left, right, (-2, 12), gain, low, high, 690, 88)
            + line(left, 690, right, 690, GRAY)
        )
        zero = left + (right - left) * 2 / 14
        b.append(
            line(zero, 602, zero, 694, WHITE, 1.5)
            + text(zero, 712, "0", 13, GRAY, "middle")
            + text(left + (right - left) * 12 / 14, 712, "+10%", 13, GRAY, "middle")
        )
    b.append(
        text(
            44,
            776,
            "Words and percentages in the diagram are an example. Gains are measured and published with the MoHP paper.",
            15,
            GRAY,
        )
    )
    save(
        "mohp",
        800,
        "MoHP: DFlash2 and the MTP layer pick the first word together",
        "".join(b),
    )


def caspeer():
    b = [
        heading(
            "CASPEeR · making unnecessary computations disappear",
            "Calibrated Adaptive Screening with Per-token Error Estimation and Rescoring: sort fast, then compute right.",
        )
    ]
    b.append(panel(44, 132, 500, 400, "The vocabulary", "248,320 tokens"))
    columns, rows = 44, 27
    kept = {53, 159, 300, 378, 497, 611, 742, 829, 986, 1097}
    for n in range(columns * rows):
        x, y = 66 + n % columns * 10.4, 162 + n // columns * 11.4
        b.append(
            rect(
                x,
                y,
                8,
                8.6,
                GOLD if n in kept else "#2b2b2b",
                1.5,
                'class="beat"' if n in kept else "",
            )
        )
    b.append(
        text(
            66,
            498,
            "1 square = about 200 tokens. In gold: the 2,048 kept at most,",
            14,
            SOFT,
        )
        + text(66, 518, "to scale. Less than 1% of the vocabulary.", 14, SOFT)
    )
    b.append(arrow(548, 320, 588, 320))
    b.append(panel(594, 132, 262, 400, "Screen", "2-bit"))
    b.append(
        text(725, 200, "2-bit", 46, WHITE, "middle", 800, True)
        + text(725, 228, "a light copy scores them all", 15, SOFT, "middle")
    )
    for i, (name, value, margin) in enumerate(
        (("rings", 118, 24), ("moons", 92, 34), ("ringing", 66, 14))
    ):
        y, keep = 276 + i * 50, value + margin >= 100
        b.append(
            text(616, y, name, 14, WHITE if keep else GRAY)
            + rect(616, y + 8, value, 10, SOFT if keep else "#555555")
        )
        b.append(
            rect(
                616 + value,
                y + 8,
                margin,
                10,
                GOLD if keep else "#6b5520",
                2,
                'opacity=".75"',
            )
            + text(
                834,
                y + 17,
                "kept" if keep else "dropped",
                13,
                GOLD if keep else GRAY,
                "end",
            )
        )
    b.append(line(716, 262, 716, 402, WHITE, 1.5, 'stroke-dasharray="4 4"'))
    b.append(
        text(725, 440, "Each token has its own", 14, SOFT, "middle")
        + text(725, 460, "error margin (in gold).", 14, SOFT, "middle")
        + text(725, 490, "Innocent until proven unlikely.", 14, GOLD, "middle", 650)
    )
    b.append(arrow(860, 320, 900, 320))
    b.append(panel(906, 132, 250, 400, "Rescore", "6-bit"))
    b.append(
        text(1031, 200, "6-bit", 46, GOLD, "middle", 800, True)
        + text(1031, 228, "the real weights decide", 15, SOFT, "middle")
    )
    b.append(
        text(
            1031,
            290,
            "3.72 ms",
            26,
            GRAY,
            "middle",
            600,
            True,
            'text-decoration="line-through"',
        )
        + text(1031, 314, "a cycle, before", 14, GRAY, "middle")
    )
    b.append(
        text(1031, 382, "≈ 1.8 ms", 40, WHITE, "middle", 800, True)
        + text(1031, 408, "a cycle, after", 14, SOFT, "middle")
    )
    b.append(
        text(1031, 460, "Too close to call?", 14, SOFT, "middle")
        + text(1031, 480, "Back to the full projection.", 14, GOLD, "middle", 650)
    )
    for i, (number, name, note) in enumerate(
        (
            ("+7.84%", "first panel", "48 prompts, CI +7.6 to +8.1"),
            ("+7.61%", "confirmation, fresh prompts", "48 prompts, CI +7.3 to +7.9"),
            (
                "3 / 48,011",
                "top-20 discrepancies",
                "checked row by row",
            ),
            ("472 / 480", "identical texts", "with and without CASPEeR"),
        )
    ):
        x = 44 + i * 281
        b.append(
            panel(x, 562, 269, 124)
            + text(x + 20, 612, number, 31, GOLD, weight=800, mono=True)
            + text(x + 20, 642, name, 16, WHITE, weight=600)
            + text(x + 20, 666, note, 14, GRAY)
        )
    b.append(
        text(
            44,
            722,
            "The method is approximate: a measured equivalence, not a proof. The three screening bars are an example.",
            15,
            GRAY,
        )
    )
    save(
        "caspeer",
        748,
        "CASPEeR: 2-bit screening of the vocabulary, then 6-bit rescoring",
        "".join(b),
    )


def steps():
    b = [
        heading(
            "Same model, four engines",
            "192 answers to 48 fresh prompts, the four versions taking turns. Speed is tokens divided by time.",
        )
    ]
    names = [
        ("DFlash2 + French", "the baseline"),
        ("+ MoHP", "two predictors"),
        ("+ CASPEeR", "2-bit screening"),
        ("+ 10% floor", "that is 0.5.4"),
    ]
    charts = [
        ("Tokens a cycle", "more = better", [3.041, 3.298, 3.298, 3.075], 2, 3.6),
        ("Cycle time", "less = better", [29.98, 31.42, 29.17, 26.96], 1, 34),
        ("Speed", "tok/s, more = better", [101.41, 104.97, 113.07, 114.05], 1, 124),
    ]
    for i, (name, note) in enumerate(names):
        b.append(
            text(44, 214 + i * 74, name, 18, GOLD if i == 3 else WHITE, weight=650)
            + text(44, 236 + i * 74, note, 14, GRAY)
        )
    for c, (title, note, values, digits, top) in enumerate(charts):
        x = 232 + c * 314
        b.append(panel(x, 136, 296, 344, title, note))
        for i, value in enumerate(values):
            y = 190 + i * 74
            b.append(
                rect(x + 20, y, 170, 36, "#202020", 3)
                + rect(
                    x + 20,
                    y,
                    170 * value / top,
                    36,
                    "url(#gold)" if i == 3 else SOFT,
                    3,
                )
            )
            b.append(
                text(
                    x + 278,
                    y + 25,
                    fmt(value, digits) + (" ms" if c == 1 else ""),
                    18,
                    GOLD if i == 3 else WHITE,
                    "end",
                    750,
                    True,
                )
            )
    b.append(
        text(
            44,
            520,
            "MoHP guesses better but lengthens the cycle. CASPEeR shortens it with the same tokens a cycle. The floor trades a few tokens for time:",
            15,
            SOFT,
        )
    )
    b.append(
        text(
            44,
            542,
            "its own gain, +0.54%, is still uncertain (CI −0.6 to +1.7). Bars start at 0.",
            15,
            SOFT,
        )
    )
    save("steps", 568, "Tokens a cycle, cycle time and speed at each step", "".join(b))


def budget():
    b = [
        heading(
            "Where the 28 ms of a cycle go",
            "GPU time by job, with CASPEeR and 8 slots. Hatched: the least it takes to read the weights from memory (deduced).",
        )
    ]
    parts = [
        ("Experts", 12.2, 10.1, GOLD),
        ("Projections", 6.9, 6.4, "#c9952c"),
        ("Hyper-connections", 2.7, 2.2, "#9a7327"),
        ("Vocabulary", 1.6, 1.4, WHITE),
        ("Everything else", 5.0, 1.4, "#777777"),
    ]
    total, x = sum(part[1] for part in parts), 44.0
    b.append(
        '<defs><pattern id="hatch" width="7" height="7" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect width="2.4" height="7" fill="#0d0d0d" fill-opacity=".55"/></pattern></defs>'
    )
    for i, (name, time, least, color) in enumerate(parts):
        w = time / total * 1112
        b.append(
            rect(x, 128, w - 3, 84, color, 4)
            + rect(x, 128, (w - 3) * least / time, 84, "url(#hatch)", 4)
        )
        x += w
        left = 44 + i * 226
        about = "≈ " if name in ("Vocabulary", "Everything else") else ""
        b.append(
            rect(left, 244, 14, 14, color, 3)
            + text(left + 22, 257, name, 17, WHITE, weight=600)
        )
        b.append(
            text(left, 294, about + fmt(time) + " ms", 27, WHITE, weight=750, mono=True)
            + text(left, 318, f"{fmt(least)} of it reading", 14, GRAY)
        )
    b.append(
        text(
            44,
            362,
            "Memory is the wall. Two ways past it: read less, that is CASPEeR; guess better, that is MoHP.",
            17,
            GOLD,
            weight=600,
        )
    )
    save("budget", 392, "Where the time of a cycle goes", "".join(b))


def peak():
    rank8 = [
        (40, 0.811),
        (65, 0.859),
        (100, 0.871),
        (170, 0.899),
        (300, 0.846),
        (350, 0.764),
        (420, 0.758),
        (600, 0.609),
    ]
    rank32 = [
        (5, 0.714),
        (11, 0.779),
        (17, 0.815),
        (25, 0.834),
        (40, 0.844),
        (55, 0.879),
        (75, 0.864),
        (110, 0.847),
        (150, 0.821),
        (210, 0.795),
        (300, 0.657),
    ]
    b = [
        heading(
            "PEAK · focusing a telescope, to train an AI",
            "Too slow or too fast, and learning is out of focus. Probe both sides, then aim for the peak.",
        )
    ]
    b.append(
        panel(
            44,
            132,
            740,
            420,
            "Gain by learning rate",
            "higher = better",
        )
    )

    def X(rate):
        return (
            112 + (math.log(rate) - math.log(4)) / (math.log(800) - math.log(4)) * 640
        )

    def Y(gain):
        return 500 - (gain - 0.55) / 0.4 * 320

    for gain in (0.6, 0.7, 0.8, 0.9):
        b.append(
            line(112, Y(gain), 752, Y(gain), "#242424")
            + text(102, Y(gain) + 5, fmt(gain, 1, True), 13, GRAY, "end")
        )
    for rate in (5, 10, 20, 50, 100, 200, 500):
        b.append(text(X(rate), 522, str(rate), 13, GRAY, "middle"))
    b.append(
        text(752, 542, "learning rate, in millionths", 13, GRAY, "end")
        + text(112, 172, "points of first-token acceptance", 13, GRAY)
    )
    for points, control, color, name, at in (
        (rank32, (62, 0.878), WHITE, "Big LoRA, rank 32", 24),
        (rank8, (150, 0.903), GOLD, "Small LoRA, rank 8", 48),
    ):
        curve = cubic([(math.log(r), g) for r, g in points])
        first, last = math.log(points[0][0]), math.log(points[-1][0])
        path = " ".join(
            f"{X(math.exp(u)):.1f},{Y(curve(u)):.1f}"
            for u in (first + (last - first) * i / 80 for i in range(81))
        )
        b.append(
            f'<polyline points="{path}" fill="none" stroke="{color}" stroke-width="2.5" opacity=".75"/>'
        )
        for rate, gain in points:
            b.append(
                f'<circle cx="{X(rate):.1f}" cy="{Y(gain):.1f}" r="5.5" fill="{color}" stroke="{PANEL}" stroke-width="2"/>'
            )
        cx, cy = X(control[0]), Y(control[1])
        b.append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="13" fill="none" stroke="{color}" stroke-width="2" class="beat"/><circle cx="{cx:.1f}" cy="{cy:.1f}" r="4" fill="{color}"/>'
        )
        b.append(line(cx, cy + 14, cx, 500, color, 1, 'stroke-dasharray="3 5"'))
        b.append(
            rect(150, 410 + at, 14, 14, color, 7) + text(172, 422 + at, name, 15, WHITE)
        )
    b.append(text(150, 494, "Circle: control run, forecast first", 14, GRAY))
    b.append(panel(808, 132, 348, 420, "The training"))
    for i, (number, note, more) in enumerate(
        (
            ("1,009,917", "writing cycles learned from", "by the layers that ship"),
            ("+0.903", "observed, +0.898 forecast", "rank 8, at 404,125 cycles"),
            ("+0.878", "observed, +0.871 forecast", "rank 32, at 404,125 cycles"),
            (
                "+1.1%",
                "speed vs. the original layer",
                "388 prompts, CI +0.2 to +2.0",
            ),
        )
    ):
        y = 192 + i * 94
        b.append(
            text(830, y, number, 32, GOLD, weight=800, mono=True)
            + text(830, y + 24, note, 15, WHITE)
            + text(830, y + 44, more, 13, GRAY)
        )
    b.append(
        text(
            44,
            588,
            "Curves: cubics fitted to the runs, controls left out. One forecast missed, rank 8 at 498,478 cycles: +0.915 forecast, +0.837 observed.",
            14,
            GRAY,
        )
    )
    save(
        "peak",
        614,
        "PEAK: gain of both LoRAs by learning rate",
        "".join(b),
    )


def cubic(points):
    """The least-squares cubic through `points`, centred to keep the system well posed."""
    middle = sum(x for x, _ in points) / len(points)
    m = [
        [sum((x - middle) ** (i + j) for x, _ in points) for j in range(4)]
        + [sum(y * (x - middle) ** i for x, y in points)]
        for i in range(4)
    ]
    for i in range(4):
        pivot = max(range(i, 4), key=lambda k: abs(m[k][i]))
        m[i], m[pivot] = m[pivot], m[i]
        m[i] = [v / m[i][i] for v in m[i]]
        for k in range(4):
            if k != i:
                m[k] = [v - m[k][i] * w for v, w in zip(m[k], m[i])]
    return lambda x: sum(m[i][4] * (x - middle) ** i for i in range(4))


def graveyard():
    b = [
        heading(
            "The graveyard of ideas",
            "Measured, then buried. Some lose, some are still uncertain: none has shown a gain.",
        )
    ]
    graves = [
        ("Second token", "proposed by MTP", "−0.69%", "CI −1.9 to +0.6"),
        ("Drafter", "in 3 bits", "−0.79%", "CI −5.4 to +4.0"),
        ("Live costs", "tuned while writing", "−1.0%", "± 0.7"),
        ("13% floor", "instead of 10", "+0.04%", "CI −1.1 to +1.2"),
        ("17 pairings", "MTP + drafter", "0 of 17", "before width was tuned"),
        ("Parallel GPU", "with barriers", "+0.5%", "more time a cycle"),
        ("Preloading", "the weights", "0.000 ms", "± 0.039"),
        ("simd_shuffle", "shared weights", "19.3 ms", "instead of 11.7"),
        ("Seven kernels", "rewritten for the GPU", "0 of 7", "came out faster"),
        ("Experts", "picked in batches", "−1.4%", "± 0.7"),
    ]
    b.append(
        f'<ellipse cx="1030" cy="80" rx="200" ry="120" fill="url(#glow)"/><circle cx="1086" cy="62" r="26" fill="{GOLD}" opacity=".9"/><circle cx="1097" cy="55" r="22" fill="{BG}"/>'
    )
    for i, (name, more, number, note) in enumerate(graves):
        x, y = 44 + i % 5 * 224, 130 + i // 5 * 262
        b.append(
            f'<path d="M{x + 8} {y + 214}V{y + 76}a100 72 0 0 1 200 0V{y + 214}z" fill="#1b1b1b" stroke="{LINE}" stroke-width="1.5"/>'
        )
        b.append(
            text(x + 108, y + 52, "✝", 20, DEEP, "middle")
            + text(x + 108, y + 86, name, 18, WHITE, "middle", 700)
            + text(x + 108, y + 107, more, 14, SOFT, "middle")
        )
        b.append(
            text(x + 108, y + 155, number, 27, GOLD, "middle", 800, True)
            + text(x + 108, y + 180, note, 13, GRAY, "middle")
        )
        b.append(
            f'<path d="M{x - 2} {y + 214}h220" stroke="{DEEP}" stroke-width="3" stroke-linecap="round" stroke-dasharray="9 6 22 5"/>'
        )
    b.append(
        text(
            44,
            672,
            "Percentages are writing speed, except “Parallel GPU” (cycle time). Different protocols on development builds: do not add them up.",
            14,
            GRAY,
        )
    )
    save("graveyard", 698, "Ten ideas tried without a proven gain", "".join(b))


def engine():
    b = [heading("Inside the machine", "One memory, one engine, all of it on the Mac.")]
    b.append(panel(44, 132, 236, 396, "You", "local"))
    for i, (name, note) in enumerate(
        (
            ("Plouf.app", "Chat, Live, settings"),
            ("Web page", "phone, tablet"),
            ("Agents", "Claude Code, Codex, Pi…"),
            ("API", "OpenAI and Anthropic"),
        )
    ):
        y = 160 + i * 90
        b.append(
            rect(62, y, 200, 74, "#1d1d1d", 8, f'stroke="{LINE}"')
            + text(80, y + 32, name, 18, WHITE, weight=650)
            + text(80, y + 56, note, 14, GRAY)
        )
    b.append(arrow(284, 330, 322, 330))
    b.append(panel(328, 132, 828, 396, "Metal engine", "C++ · GPU"))
    b.append(panel(352, 170, 232, 150, "Prompt cache"))
    b.append(
        text(370, 210, "What it has read once", 16, WHITE)
        + text(370, 232, "is not read again.", 16, WHITE)
        + text(370, 268, "In RAM, then on the SSD", 14, GRAY)
        + text(370, 290, "if you want it to.", 14, GRAY)
    )
    b.append(panel(352, 356, 232, 150, "Vision"))
    b.append(
        text(370, 396, "0 MB until there is", 16, WHITE)
        + text(370, 418, "a picture.", 16, WHITE)
        + text(370, 454, "860 MB loaded in 0.1 s,", 14, GRAY)
        + text(370, 476, "freed after a minute.", 14, GRAY)
    )
    b.append(arrow(588, 245, 618, 245) + arrow(588, 431, 618, 431))
    b.append(panel(624, 170, 232, 336, "Guess", "MoHP"))
    for i, (name, color) in enumerate(
        (
            ("Retrained MTP", GOLD),
            ("DFlash2", GOLD),
            ("40,768 French tokens", SOFT),
            ("Text already written", SOFT),
        )
    ):
        b.append(
            rect(
                642,
                200 + i * 72,
                196,
                54,
                "#201a0c" if color == GOLD else "#1d1d1d",
                8,
                f'stroke="{color if color == GOLD else LINE}"',
            )
            + text(740, 233 + i * 72, name, 16, color, "middle", 600)
        )
    b.append(arrow(860, 300, 890, 300))
    b.append(
        f'<path d="M890 420 H864" stroke="{GOLD}" stroke-width="2" class="flow" marker-end="url(#tip)"/>'
    )
    b.append(panel(896, 170, 236, 336, "Verify", "CASPEeR"))
    b.append(
        rect(914, 200, 200, 150, "url(#gold)", 10)
        + text(1014, 258, "QWEN4", 30, BG, "middle", 800, True)
        + text(1014, 284, "35 billion", 16, BG, "middle", 650)
        + text(1014, 306, "3 billion at work", 16, BG, "middle", 650)
    )
    b.append(
        rect(914, 366, 200, 54, "#201a0c", 8, f'stroke="{GOLD}"')
        + text(1014, 399, "2-bit, then 6-bit", 16, GOLD, "middle", 600)
    )
    b.append(
        text(1014, 452, "Words kept or corrected,", 14, GRAY, "middle")
        + text(1014, 474, "then around again.", 14, GRAY, "middle")
    )
    b.append(
        text(
            44,
            566,
            "The network only downloads models. In a conversation nothing leaves the Mac, unless you open the server yourself or an agent goes online.",
            14,
            GRAY,
        )
    )
    save("engine", 592, "How Plouf is built", "".join(b))


def timeline():
    b = [heading("Five days", "From a fork of Splash to 0.6.0.")]
    stops = [
        (
            "22 Dec",
            "0.1 → 0.5.3",
            "Eight versions in a day.",
            "Speed: 0.0% ± 0.9",
        ),
        ("23 Dec", "0.5.3.1", "French tokens.", "+1.9% ± 1.4"),
        ("24 Dec", "0.5.4", "MoHP and CASPEeR.", "+15.2% vs. 1.9.0"),
        ("25 Dec", "PEAK", "MTP training.", "1,009,917 cycles"),
        ("26 Dec", "0.5.5", "Retrained MTP.", "+15.8% vs. 1.9.1"),
        ("26 Dec", "0.6.0", "Live, vision on demand.", "same decoding engine"),
    ]
    b.append(line(70, 158, 1130, 158, GOLD, 3, 'class="flow"'))
    for i, (day, name, what, number) in enumerate(stops):
        x, now = 44 + i * 188, i == 5
        b.append(
            f'<circle cx="{x + 26}" cy="158" r="{13 if now else 9}" fill="{GOLD if now else BG}" stroke="{GOLD}" stroke-width="3" {'class="beat"' if now else ""}/>'
        )
        b.append(
            text(x, 130, day, 15, GRAY)
            + text(x, 214, name, 25, GOLD if now else WHITE, weight=800, mono=True)
        )
        b.append(text(x, 242, what, 14, SOFT) + text(x, 264, number, 14, GRAY))
    save(
        "timeline",
        294,
        "Plouf's versions, 22 to 26 December 2026",
        "".join(b),
    )


def install():
    """The button under the hero, which links to the installer."""
    b = [
        rect(300, 12, 600, 96, "url(#gold)", 16, 'class="beat"'),
        text(
            600,
            58,
            "ONE-CLICK INSTALL",
            34,
            BG,
            "middle",
            850,
            more='letter-spacing="1.5"',
        ),
        text(600, 88, "download · double-click · done", 17, BG, "middle", 600),
        '<path d="M348 34v34m-14-13l14 15l14-15M330 84h36" fill="none" stroke="#0d0d0d" stroke-width="5" '
        'stroke-linecap="round" stroke-linejoin="round"/>',
    ]
    save("install", 120, "One-click install: download, double-click, done", "".join(b))


if __name__ == "__main__":
    for draw in (
        hero,
        match,
        duels,
        cycle,
        mohp,
        caspeer,
        steps,
        budget,
        peak,
        graveyard,
        engine,
        timeline,
        install,
    ):
        draw()
    print(
        "\n".join(
            f"{path.name} {path.stat().st_size // 1024} KB"
            for path in sorted(OUT.glob("*.svg"))
        )
    )
