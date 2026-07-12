#!/usr/bin/env python3
"""
Generate abstract cover art for a DJ set folder.

This exists because cover art for each collection built during development
was written as a one-off script per collection (make_covers_v2.py,
make_covers_adventure.py, etc.) with near-identical chrome (title/eyebrow/tag
overlay) and only the background generator actually varying. This module is
that pattern generalized: reusable chrome, swappable abstract backgrounds.

Design principle (see the artifact-design skill's "avoid AI-generated design"
guidance for the same idea applied to web UI): the background generator
should encode something true about the set -- its actual measured energy,
its genre's real sonic signature -- not a generic "music cover" template.
The `style` presets below are starting points; when possible, pick or tune
one based on the set's actual character (its README narrative, its BPM,
its measured percussive_ratio/bass_energy from sort_engine.py) rather than
defaulting to whichever preset is first in the list.

Usage:
    python3 cover_art.py <output_path.jpg> \
        --eyebrow "SERIES NAME" --title "Set Title" --tag "GENRE / MOOD" \
        --style radial-pulse --seed 6

Styles: radial-pulse, wave-lines, particle-field, burst-spikes,
        confetti, sunrise-gradient, arc-bridge, jagged-waveform
"""
import argparse
import math
import random

from PIL import Image, ImageDraw, ImageFilter, ImageFont

SIZE = 1500
FONT_BOLD = "/System/Library/Fonts/Supplemental/HelveticaNeue.ttc"
FONT_LIGHT = "/System/Library/Fonts/Supplemental/HelveticaNeue.ttc"


def lerp(a, b, t):
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))


def radial_gradient(size, center, inner, outer, radius_scale=1.0):
    img = Image.new("RGB", (size, size))
    px = img.load()
    cx, cy = center
    max_r = math.hypot(max(cx, size - cx), max(cy, size - cy)) * radius_scale
    for y in range(size):
        for x in range(size):
            r = min(1.0, math.hypot(x - cx, y - cy) / max_r)
            px[x, y] = lerp(inner, outer, r)
    return img


def vertical_gradient(size, top, bottom):
    img = Image.new("RGB", (size, size))
    px = img.load()
    for y in range(size):
        col = lerp(top, bottom, y / size)
        for x in range(size):
            px[x, y] = col
    return img


def add_grain(img, amount=5):
    import numpy as np
    arr = np.array(img).astype(int)
    noise = np.random.randint(-amount, amount, arr.shape)
    return Image.fromarray(np.clip(arr + noise, 0, 255).astype("uint8"))


def draw_text_block(draw, size, eyebrow, title, tag):
    margin = 90
    eyebrow_font = ImageFont.truetype(FONT_LIGHT, 32)
    title_font = ImageFont.truetype(FONT_BOLD, 86)
    tag_font = ImageFont.truetype(FONT_LIGHT, 28)
    draw.text((margin, margin), eyebrow, font=eyebrow_font, fill=(255, 255, 255, 220))
    words = title.split()
    lines, cur = [], ""
    for w in words:
        test = (cur + " " + w).strip()
        bbox = draw.textbbox((0, 0), test, font=title_font)
        if bbox[2] - bbox[0] > size - 2 * margin and cur:
            lines.append(cur)
            cur = w
        else:
            cur = test
    if cur:
        lines.append(cur)
    y = size - margin - len(lines) * 98 - 55
    for line in lines:
        draw.text((margin, y), line, font=title_font, fill=(255, 255, 255))
        y += 98
    draw.text((margin, size - margin), tag, font=tag_font, fill=(255, 255, 255, 200))


# --- background styles -------------------------------------------------
# Each takes (rng, colors) where colors is a dict of hex/RGB tuples the
# caller supplies (or defaults are used); returns a PIL Image.

def style_radial_pulse(rng, c):
    img = radial_gradient(SIZE, (SIZE * 0.5, SIZE * 0.5), c.get("inner", (25, 15, 45)), c.get("outer", (3, 2, 8)), 1.2)
    draw = ImageDraw.Draw(img, "RGBA")
    cx, cy = SIZE * 0.5, SIZE * 0.5
    for i, r in enumerate(range(40, 750, 55)):
        alpha = max(0, 110 - i * 7)
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=c.get("ring", (180, 140, 255)) + (alpha,), width=2 if i % 2 == 0 else 4)
    return img.filter(ImageFilter.GaussianBlur(0.5))


def style_wave_lines(rng, c):
    img = vertical_gradient(SIZE, c.get("top", (120, 66, 38)), c.get("bottom", (35, 18, 12)))
    draw = ImageDraw.Draw(img, "RGBA")
    for i in range(9):
        y0 = SIZE * 0.3 + i * 40
        pts = [(x, y0 + math.sin(x * 0.008 + i * 0.7) * 35) for x in range(0, SIZE + 20, 15)]
        draw.line(pts, fill=c.get("line", (255, 200, 150)) + (70 - i * 5,), width=5)
    return img.filter(ImageFilter.GaussianBlur(0.9))


def style_particle_field(rng, c):
    img = radial_gradient(SIZE, (SIZE * 0.5, SIZE * 0.65), c.get("inner", (60, 42, 30)), c.get("outer", (10, 6, 4)), 1.3)
    draw = ImageDraw.Draw(img, "RGBA")
    for _ in range(140):
        x, y = rng.uniform(0, SIZE), rng.uniform(0, SIZE)
        r = rng.uniform(1, 3.5)
        a = rng.randint(30, 140)
        draw.ellipse([x - r, y - r, x + r, y + r], fill=c.get("particle", (230, 190, 140)) + (a,))
    return img.filter(ImageFilter.GaussianBlur(0.4))


def style_burst_spikes(rng, c):
    img = vertical_gradient(SIZE, c.get("top", (25, 4, 6)), c.get("bottom", (60, 8, 8)))
    draw = ImageDraw.Draw(img, "RGBA")
    cx, cy = SIZE * 0.5, SIZE * 0.52
    for _ in range(60):
        ang = rng.uniform(0, 2 * math.pi)
        length = rng.uniform(200, 700)
        x2, y2 = cx + math.cos(ang) * length, cy + math.sin(ang) * length
        draw.line([(cx, cy), (x2, y2)], fill=c.get("spike", (255, 60, 40)) + (rng.randint(30, 90),), width=2)
    return img.filter(ImageFilter.GaussianBlur(0.7))


def style_confetti(rng, c):
    img = vertical_gradient(SIZE, c.get("top", (255, 60, 200)), c.get("bottom", (60, 20, 160)))
    draw = ImageDraw.Draw(img, "RGBA")
    palette = c.get("confetti", [(255, 240, 60, 90), (60, 230, 255, 90), (255, 255, 255, 70)])
    for _ in range(50):
        x, y = rng.uniform(0, SIZE), rng.uniform(0, SIZE)
        r = rng.uniform(15, 70)
        col = rng.choice(palette)
        if rng.choice(["circle", "square"]) == "circle":
            draw.ellipse([x - r, y - r, x + r, y + r], fill=col)
        else:
            draw.rectangle([x - r, y - r, x + r, y + r], fill=col)
    return img.filter(ImageFilter.GaussianBlur(2.0))


def style_sunrise_gradient(rng, c):
    top, mid, bottom = c.get("top", (255, 205, 130)), c.get("mid", (235, 120, 130)), c.get("bottom", (60, 40, 90))
    img = Image.new("RGB", (SIZE, SIZE))
    px = img.load()
    for y in range(SIZE):
        t = y / SIZE
        col = lerp(top, mid, t / 0.5) if t < 0.5 else lerp(mid, bottom, (t - 0.5) / 0.5)
        for x in range(SIZE):
            px[x, y] = col
    draw = ImageDraw.Draw(img, "RGBA")
    sun_cx, sun_cy, sun_r = SIZE * 0.72, SIZE * 0.32, 260
    draw.ellipse([sun_cx - sun_r, sun_cy - sun_r, sun_cx + sun_r, sun_cy + sun_r], fill=(255, 240, 210, 235))
    return img.filter(ImageFilter.GaussianBlur(1.0))


def style_arc_bridge(rng, c):
    left, right = c.get("left", (40, 60, 110)), c.get("right", (150, 70, 40))
    img = Image.new("RGB", (SIZE, SIZE))
    px = img.load()
    for x in range(SIZE):
        col = lerp(left, right, x / SIZE)
        for y in range(SIZE):
            px[x, y] = col
    draw = ImageDraw.Draw(img, "RGBA")
    cx, cy = SIZE * 0.5, SIZE * 0.62
    for i in range(5):
        r = 500 - i * 70
        draw.arc([cx - r, cy - r * 0.6, cx + r, cy + r * 0.6], start=180, end=360, fill=(255, 255, 255, 70 - i * 8), width=4)
    return img.filter(ImageFilter.GaussianBlur(0.8))


def style_jagged_waveform(rng, c):
    img = Image.new("RGB", (SIZE, SIZE), c.get("bg", (6, 2, 2)))
    draw = ImageDraw.Draw(img, "RGBA")
    cy = SIZE * 0.55
    pts = [(0, cy)]
    x = 0
    while x < SIZE:
        spike = rng.uniform(-1, 1) * rng.choice([30, 250, 450, 60])
        x += rng.randint(6, 24)
        pts.append((x, cy + spike))
    draw.line(pts, fill=c.get("wave", (255, 40, 30)) + (230,), width=3)
    for i in range(3):
        offset_pts = [(px, py + (i + 1) * 14) for px, py in pts]
        draw.line(offset_pts, fill=c.get("wave_echo", (255, 80, 40)) + (40,), width=2)
    return img.filter(ImageFilter.GaussianBlur(0.3))


STYLES = {
    "radial-pulse": style_radial_pulse,
    "wave-lines": style_wave_lines,
    "particle-field": style_particle_field,
    "burst-spikes": style_burst_spikes,
    "confetti": style_confetti,
    "sunrise-gradient": style_sunrise_gradient,
    "arc-bridge": style_arc_bridge,
    "jagged-waveform": style_jagged_waveform,
}


def make_cover(eyebrow, title, tag, style="radial-pulse", seed=0, colors=None):
    rng = random.Random(seed)
    img = STYLES[style](rng, colors or {})
    img = add_grain(img, 5)
    draw = ImageDraw.Draw(img, "RGBA")
    draw_text_block(draw, SIZE, eyebrow, title, tag)
    return img.convert("RGB")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("output_path")
    ap.add_argument("--eyebrow", required=True, help="Series/collection name, e.g. 'SIGNAL' or 'ADVENTURE'")
    ap.add_argument("--title", required=True, help="This set's title, e.g. 'Cold Start'")
    ap.add_argument("--tag", required=True, help="Genre/mood line, e.g. 'DEEP HOUSE / ORGANIC HOUSE'")
    ap.add_argument("--style", default="radial-pulse", choices=list(STYLES.keys()))
    ap.add_argument("--seed", type=int, default=0, help="Vary this per set so identical styles don't look identical")
    args = ap.parse_args()

    img = make_cover(args.eyebrow, args.title, args.tag, style=args.style, seed=args.seed)
    img.save(args.output_path, quality=92)
    print(f"wrote {args.output_path}")


if __name__ == "__main__":
    main()
