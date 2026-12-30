"""Draw a limited-palette grip from a ray-marched depth map."""

import argparse
from pathlib import Path
import numpy as np
from PIL import Image
from hand import Hand, trace, outlines, marks, OBJ

SKIN = [(166, 74, 62), (222, 128, 86), (250, 178, 126), (255, 222, 160)]
ROD = [(104, 48, 38), (166, 88, 46), (218, 136, 66), (250, 190, 104)]
CLOTH = [(14, 62, 74), (24, 98, 104), (40, 140, 134), (86, 186, 164)]
OUTLINE, INTERIOR, NAIL = ((58, 20, 40), (112, 42, 52), (255, 214, 176))


def clean(shade, region, passes=2):
    for _ in range(passes):
        votes = np.zeros((*shade.shape, 4))
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                v, z = (
                    np.roll(shade, (dy, dx), (0, 1)),
                    np.roll(region, (dy, dx), (0, 1)),
                )
                for k in range(4):
                    votes[..., k] += (v == k) & (z == region)
        shade = np.where(votes.max(-1) >= 5, votes.argmax(-1), shade)
    return shade


def draw(hand, light=(-0.35, 0.8, 0.5), sleeve=-0.42, **camera):
    g = trace(hand, **camera)
    ids = g["ids"].copy()
    ids[(ids == 0) & (g["point"][..., 1] < sleeve)] = 7
    g["ids"] = ids
    h = ids >= 0
    n = np.array(light) / np.linalg.norm(light)
    b = g["normal"] @ n * 0.62 + g["ao"] * 0.5
    shade = clean(np.digitize(b, [0.16, 0.52, 1.0]), ids)
    im = np.zeros((*ids.shape, 4), np.uint8)
    for region, pal in ((h & (ids < OBJ), SKIN), (ids == OBJ, ROD), (ids == 7, CLOTH)):
        im[region, :3] = np.array(pal, np.uint8)[shade[region]]
    im[h, 3] = 255
    nail, crease = marks(hand, g)
    im[crease & (shade > 0), :3] = SKIN[0]
    im[nail, :3] = NAIL
    edge = nail & ~(
        np.roll(nail, 1, 0)
        & np.roll(nail, -1, 0)
        & np.roll(nail, 1, 1)
        & np.roll(nail, -1, 1)
    )
    im[edge & (shade < 3), :3] = SKIN[1]
    outside, inside = outlines(g)
    im[inside, :3] = INTERIOR
    im[outside] = (*OUTLINE, 255)
    return (Image.fromarray(im), g)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("output", type=Path)
    for n, v in (
        ("radius", 0.15),
        ("scale", 62),
        ("yaw", 12),
        ("pitch", 0),
        ("roll", -14),
    ):
        a.add_argument("--" + n, type=float, default=v)
    a.add_argument("--shape", choices=["cylinder", "sphere"], default="cylinder")
    o = a.parse_args()
    draw(
        Hand(o.radius, shape=o.shape),
        scale=o.scale,
        yaw=o.yaw,
        pitch=o.pitch,
        roll=o.roll,
        mirror=True,
    )[0].save(o.output)
