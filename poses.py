"""Sample support polygons and collision depths for four full-body poses."""

from functools import lru_cache
from itertools import combinations
import json
import numpy as np
from PIL import Image, ImageDraw
from body import segment, BASE
from hand import Hand

POSES = {
    "seated": (50, 6, ((90, 0), (90, 0)), ((18, 67), (18, 67))),
    "kneeling": (
        52,
        -6,
        ((0, -np.degrees(np.arccos(3 / 43))), (0, -np.degrees(np.arccos(3 / 43)))),
        ((12, 56), (12, 56)),
    ),
    "pull": (None, -9, ((38, 7), (7, -38)), ((54, 108), (54, 108))),
    "fall": (None, 68, ((32, -37), (66, 8)), ((33, 13), (98, 64))),
}


@lru_cache(None)
def hand(closes):
    return Hand(0.15, axis=(1, 0, 0), close=closes)


def build(name):
    height, t, legs, arms = POSES[name]
    k = np.zeros(3)
    h = segment(k, 180 - t, 52)
    parts = {}
    masses = []
    axes = {}

    def add_segment(id, a, b, r, s=None, weight=0):
        n = max(2, int(np.linalg.norm(b - a) * 2) + 1)
        parts.setdefault(id, []).extend(
            np.column_stack(
                (np.linspace(a, b, n), np.linspace(r, r if s is None else s, n))
            )
        )
        if weight:
            masses.append(((a + b) / 2, weight))

    def point(id, p, r, weight=0):
        add_segment(id, p, p, r, weight=weight)

    add_segment("pelvis", k - [0, 0, 9], k + [0, 0, 9], 11, weight=14)
    add_segment("torso", k, h, 10, 8, 34)
    add_segment("torso", 0.68 * h - [0, 0, 7], 0.68 * h + [0, 0, 7], 12)
    add_segment("torso", h - [0, 0, 18], h + [0, 0, 18], 7)
    head = segment(h, 180 - t, 19)
    add_segment("neck", h, head, 5)
    add_segment("head", head, head + segment(k, 180 - t, 3), 10, weight=8)
    point("head", head + segment(k, 90 - t, 9), 2)
    grips = []
    for i, l in enumerate((-1, 1)):
        a = k + [0, 0, 10 * l]
        b = segment(a, legs[i][0], 43)
        c = segment(b, legs[i][1], 43)
        u = h + [0, 0, 19 * l]
        v = segment(u, arms[i][0], 31)
        w = segment(v, arms[i][1], 27)
        j = str(i)
        axes[j] = np.array([a, b, c, u, v, w])
        add_segment("thigh" + j, a, b, 9, 9, 10)
        add_segment("leg" + j, b, c, 6, 5, 4.5)
        if name == "kneeling":
            add_segment("foot" + j, c, c + [-16, 0, 0], 6, weight=1.5)
        else:
            add_segment("foot" + j, c + [-4, -2, 0], c + [15, -2, 0], 5, weight=1.5)
        add_segment("arm" + j, u, v, 8, 5, 3)
        add_segment("forearm" + j, v, w, 5, 3, 2)
        m = hand(name == "pull")
        ang = 90 if name == "pull" else arms[i][1]
        stride = segment(k, ang, 1)
        M = 8 * np.array([[0, 0, l], stride, segment(k, ang - 90, 1)])
        grips.append(w + m.center @ M)
        add_segment("hand" + j, w, w + 0.75 * M[1], 2.5, 2, 0.9)
        for finger, (q, r) in m.chains.items():
            q = w + q @ M
            add_segment("hand" + j, w + 0.28 * M[1], q[0], 1.8, 8 * r[0])
            for ix in range(3):
                add_segment("hand" + j, q[ix], q[ix + 1], 8 * r[ix], 8 * r[ix + 1])
    parts = {id: np.array(ps) for id, ps in parts.items()}
    if height is None:
        height = (18 if name == "fall" else 0) - min(
            ((ps[:, 1] - ps[:, 3]).min() for ps in parts.values())
        )
    offset = np.array([0, height, 0])
    for ps in parts.values():
        ps[:, :3] += offset
    cm = (
        np.average([p for p, m in masses], axis=0, weights=[m for p, m in masses])
        + offset
    )
    return (
        parts,
        cm,
        {j: p + offset for j, p in axes.items()},
        np.array(grips) + offset,
    )


def hull(points):
    ps = sorted(set(map(tuple, points)))

    def half(ps):
        r = []
        for p in ps:
            while len(r) > 1:
                a, b = r[-2:]
                if (b[0] - a[0]) * (p[1] - a[1]) > (b[1] - a[1]) * (p[0] - a[0]):
                    break
                r.pop()
            r.append(p)
        return r[:-1]

    return np.array(half(ps) + half(ps[::-1]) if len(ps) > 1 else ps)


def balance(points, cm):
    if not points:
        return None
    pol = hull(points)
    if len(pol) == 1:
        return -np.linalg.norm(pol[0] - cm)
    a = np.roll(pol, -1, axis=0) - pol
    b = cm - pol
    d = np.linalg.norm(
        b - np.clip((a * b).sum(1) / (a * a).sum(1), 0, 1)[:, None] * a, axis=1
    ).min()
    return float(
        d if len(pol) > 2 and np.all(a[:, 0] * b[:, 1] >= a[:, 1] * b[:, 0]) else -d
    )


def measure(name, model):
    parts, cm, axes, grips = model
    points = []
    dist = {}
    for id, p in parts.items():
        d = p[:, 1] - p[:, 3]
        if id == "pelvis" and name == "seated":
            d = d - 39
        dist[id] = round(float(d.min()), 4)
        points.extend(p[abs(d) < 1e-06][:, [0, 2]])
    joints = {
        frozenset(pair)
        for pair in [("torso", "pelvis"), ("torso", "neck"), ("neck", "head")]
    }
    for i in "01":
        for a, b in [
            ("pelvis", "thigh"),
            ("torso", "thigh"),
            ("torso", "arm"),
            ("arm", "forearm"),
            ("forearm", "hand"),
            ("thigh", "leg"),
            ("leg", "foot"),
        ]:
            joints.add(frozenset((a if a in ("torso", "pelvis") else a + i, b + i)))
    pairs = {}
    for a, b in combinations(parts, 2):
        if frozenset((a, b)) in joints:
            continue
        p, q = (parts[a], parts[b])
        d = (
            np.linalg.norm(p[:, None, :3] - q[None, :, :3], axis=2)
            - p[:, None, 3]
            - q[None, :, 3]
        )
        pairs[a + " / " + b] = round(float(d.min()), 4)
    return dict(
        cm=cm.tolist(),
        distancias=dist,
        supports=hull(points).tolist(),
        margin=balance(points, cm[[0, 2]]),
        pairs=len(pairs),
        minimum=min(pairs.values()),
        collisions={k: v for k, v in pairs.items() if v < 0},
    )


def view(name, model, ang):
    parts, cm, axes, grips = model
    c, s = (np.cos(np.radians(ang)), np.sin(np.radians(ang)))
    mat = np.array([[c, 0, -s], [0, -1, 0], [s, 0, c]])
    esc = 1.84 if name != "fall" else 1.48
    focus = np.array(
        [{"fall": 42, "seated": 19, "pull": 10, "kneeling": -10}[name], 0, 0]
    )

    def cam(p):
        return (p - focus) @ mat.T * esc + [135, 407, 0]

    def xy(p):
        return tuple(cam(p)[:2].round().astype(int))

    im = Image.new("RGB", (270, 480), "#162235")
    d = ImageDraw.Draw(im)
    d.rectangle((0, 407, 269, 479), "#273749")
    d.text((12, 18), name.upper() + "  /  " + str(ang), fill="#edd7aa")
    if name == "seated":
        d.polygon(
            [xy([x, 39, z]) for x, z in [(-18, -18), (22, -18), (22, 18), (-18, 18)]],
            "#986950",
        )
        for x in (-18, 22):
            for z in (-18, 18):
                d.line([xy([x, 39, z]), xy([x, 0, z])], "#986950", 4)
    d.line((xy(cm), xy(cm * [1, 0, 1])), "#d78b51")
    if name == "pull":
        a, b = grips
        d.line([xy(a + [26, 0, 0]), xy(a), xy(b), xy(b + [26, 0, 0])], "#ffc472", 4)
    img = np.array(im)
    z = np.full((480, 270), -100000.0)
    for id, p in parts.items():
        color = np.array(
            (235, 169, 113)
            if id.startswith(("hand", "head", "neck"))
            else (86, 196, 180)
            if id.endswith("1")
            else (79, 136, 182)
            if id.endswith("0")
            else (146, 155, 202)
        )
        for (u, v, w), r in zip(cam(p[:, :3]), p[:, 3] * esc):
            x0, y0 = (max(0, int(u - r)), max(0, int(v - r)))
            x1, y1 = (min(270, int(u + r) + 1), min(480, int(v + r) + 1))
            if x1 <= x0 or y1 <= y0:
                continue
            y, x = np.ogrid[y0:y1, x0:x1]
            dz = r * r - (x - u) ** 2 - (y - v) ** 2
            area = np.s_[y0:y1, x0:x1]
            h = np.sqrt(dz.clip(0))
            m = (dz >= 0) & (w + h > z[area])
            z[area][m] = w + h[m]
            img[area][m] = np.clip(
                color
                * (0.66 + 0.31 * h[m, None] / r - 0.14 * (x - u + y - v)[m, None] / r),
                0,
                255,
            )
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    x, y = xy(cm)
    d.ellipse((x - 3, y - 3, x + 3, y + 3), "#ffdc82", "#231c32")
    return im


if __name__ == "__main__":
    data = {}
    sheet = Image.new("RGB", (1080, 480))
    for i, n in enumerate(POSES):
        m = build(n)
        data[n] = d = measure(n, m)
        print(n, d["margin"], d["pairs"], d["minimum"], d["collisions"])
        for a in (0, 45, 90):
            im = view(n, m, a)
            im.save(BASE / f"{n}-{a}.png")
            if a == 45:
                sheet.paste(im, (270 * i, 0))
    sheet.save(BASE / "poses.png")
    (BASE / "supports.json").write_text(json.dumps(data, indent=2))
