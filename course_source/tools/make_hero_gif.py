#!/usr/bin/env python3
"""Draw the animated illustration of the home page: a default cascade in a simulated banking network.

Writes site_assets/contagion.gif and the still image site_assets/contagion.png, which visitors see
if their device asks for reduced motion. The website build copies both files and does not run this script.
Requires cairocffi (pip install cairocffi) and ffmpeg.
"""
import math
import random
import subprocess
from pathlib import Path

import cairocffi as cairo

ASSETS = Path(__file__).resolve().parent / "site_assets"
WIDTH, HEIGHT, SCALE, FPS = 540, 400, 2, 20
SEED, FIRST = 24, 27       # network draw and bank that fails first
INTERBANK, CAPITAL = 20.0, 4.5      # percent of assets; claims are equal and the recovery rate is zero
PAPER, NAVY, LINK, AMBER, RED, WHITE = "#F5F7FA", "#1F3A5F", "#B9C4D3", "#E0A530", "#A23B3B", "#FFFFFF"
START, TRAVEL, HOLD, FADE = 1.2, 0.8, 2.2, 0.8      # seconds


def rgb(colour):
    return tuple(int(colour[i:i + 2], 16) / 255 for i in (1, 3, 5))


def mix(a, b, t):
    return tuple(x + (y - x) * t for x, y in zip(a, b))


def make_network(rng, columns=7, rows=5):
    """Banks on an irregular grid; each bank lends to two to six of its nearest neighbours."""
    nodes = []
    for r in range(rows):
        for c in range(columns):
            nodes.append((40 + (c + (0.22 if r % 2 else -0.05)) * 75 + rng.uniform(-14, 14), 40 + r * 80 + rng.uniform(-15, 15)))
    edges = []
    for i, p in enumerate(nodes):
        near = sorted((j for j in range(len(nodes)) if j != i), key=lambda j: math.dist(p, nodes[j]))
        edges += [(i, j) for j in rng.sample(near[:7], rng.choice([2, 3, 4, 5, 6]))]
    return nodes, edges


def cascade(edges, n, first):
    """Round in which each bank fails (None if it survives) and round of its first loss."""
    claims = [sum(1 for e in edges if e[0] == i) for i in range(n)]
    failed, hit, loss = [None] * n, [None] * n, [0.0] * n
    failed[first], round_ = 0, 0
    while round_ in failed:
        for creditor, debtor in edges:
            if failed[debtor] == round_:
                loss[creditor] += INTERBANK / claims[creditor]
                hit[creditor] = round_ + 1 if hit[creditor] is None else hit[creditor]
        round_ += 1
        for i in range(n):
            if failed[i] is None and loss[i] > CAPITAL:
                failed[i] = round_
    return failed, hit


def draw(nodes, edges, failed, hit, time, fade):
    surface = cairo.ImageSurface(cairo.FORMAT_RGB24, WIDTH * SCALE, HEIGHT * SCALE)
    ctx = cairo.Context(surface)
    ctx.scale(SCALE, SCALE)
    ctx.set_source_rgb(*rgb(PAPER))
    ctx.paint()
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    clock = (time - START) / TRAVEL     # equals r when round r begins

    def back(colour, rest):
        return mix(rgb(colour), rgb(rest), fade)

    ctx.set_line_width(1.2)
    ctx.set_source_rgb(*rgb(LINK))
    for a, b in edges:
        ctx.move_to(*nodes[a])
        ctx.line_to(*nodes[b])
        ctx.stroke()
    for creditor, debtor in edges:      # losses travel from the failed debtor to its creditor
        if failed[debtor] is None or clock <= failed[debtor]:
            continue
        t = min(clock - failed[debtor], 1)
        t = t * t * (3 - 2 * t)
        (x0, y0), (x1, y1) = nodes[debtor], nodes[creditor]
        ctx.set_source_rgb(*back(RED, LINK))
        ctx.set_line_width(2.2 - fade)
        ctx.move_to(x0, y0)
        ctx.line_to(x0 + (x1 - x0) * t, y0 + (y1 - y0) * t)
        ctx.stroke()
    for i, (x, y) in enumerate(nodes):
        colour, radius = rgb(NAVY), 9.0
        if failed[i] is not None and clock >= failed[i]:
            t = min((clock - failed[i]) / 0.3, 1)
            colour, radius = mix(mix(rgb(NAVY), rgb(RED), t), rgb(NAVY), fade), 9 + 3.5 * math.sin(math.pi * t)
        elif hit[i] is not None and clock >= hit[i]:
            colour = mix(mix(rgb(NAVY), rgb(AMBER), min((clock - hit[i]) / 0.3, 1)), rgb(NAVY), fade)
        ctx.arc(x, y, radius + 2, 0, 2 * math.pi)
        ctx.set_source_rgb(*rgb(PAPER))
        ctx.fill()
        ctx.arc(x, y, radius, 0, 2 * math.pi)
        ctx.set_source_rgb(*colour)
        ctx.fill()
        if failed[i] is not None and clock >= failed[i] + 0.3 and fade < 1:
            ctx.set_source_rgb(*mix(rgb(WHITE), colour, fade))
            ctx.set_line_width(2)
            for s in (-1, 1):
                ctx.move_to(x - 3.3, y - 3.3 * s)
                ctx.line_to(x + 3.3, y + 3.3 * s)
            ctx.stroke()
    return surface


def main():
    nodes, edges = make_network(random.Random(SEED))
    failed, hit = cascade(edges, len(nodes), FIRST)
    share = sum(f is not None for f in failed) / len(nodes)
    rounds = max(f or 0 for f in failed)
    end = START + TRAVEL * (rounds + 1)
    total = end + HOLD + FADE
    print(f"{rounds} rounds, {share:.0%} of the banks fail, {total:.1f} seconds")
    draw(nodes, edges, failed, hit, end, 0).write_to_png(str(ASSETS / "contagion.png"))
    command = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr0", "-s", f"{WIDTH * SCALE}x{HEIGHT * SCALE}", "-r", str(FPS), "-i", "-",
               "-vf", "split[a][b];[a]palettegen=max_colors=96:stats_mode=full[p];[b][p]paletteuse=dither=none:diff_mode=rectangle", "-loop", "0", str(ASSETS / "contagion.gif")]
    pipe = subprocess.Popen(command, stdin=subprocess.PIPE)
    for k in range(round(total * FPS)):
        time = k / FPS
        fade = min(max((time - end - HOLD) / FADE, 0), 1)
        frame = draw(nodes, edges, failed, hit, time, fade)     # keep the surface alive while its buffer is read
        pipe.stdin.write(bytes(frame.get_data()))
    pipe.stdin.close()
    if pipe.wait():
        raise RuntimeError("ffmpeg failed")


if __name__ == "__main__":
    main()
