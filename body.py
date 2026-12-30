"""Orthographic mannequin in centimeters. X points forward and Y up."""

import json
from math import radians, sin, cos
from pathlib import Path
import numpy as np
from PIL import Image

BASE = Path(__file__).resolve().parent
POSES = {
    "standing": dict(
        trunk=0, head=0, legs=((5, -5), (5, -5)), arms=((-9, 12), (-9, 12))
    ),
    "run": dict(
        trunk=18, head=8, legs=((70, 4), (-18, -48)), arms=((-48, 26), (46, 132))
    ),
    "push": dict(
        trunk=23, head=5, legs=((49, -13), (13, -49)), arms=((68, 112), (68, 112))
    ),
}


def segment(p, angle, length):
    a = radians(angle)
    return p + length * np.array([sin(a), -cos(a), 0.0])


def model(pose):
    origin = np.zeros(3)
    shoulder = segment(origin, 180 - pose["trunk"], 52)
    sides = []
    for i, s in enumerate((-1, 1)):
        chains = []
        for p, ang, l in (
            (origin + [0, 0, s * 10], pose["legs"][i], (43, 43)),
            (shoulder + [0, 0, s * 19], pose["arms"][i], (31, 27)),
        ):
            q = segment(p, ang[0], l[0])
            chains.append(np.array([p, q, segment(q, ang[1], l[1])]))
        sides.append(chains)
    height = 7 - min((leg[-1, 1] for leg, arm in sides))
    for pair in sides:
        for chain in pair:
            chain[:, 1] += height
    shoulder[1] += height
    return dict(
        sides=sides,
        hip=np.array([0.0, height, 0.0]),
        shoulder=shoulder,
        head=segment(shoulder, 180 - pose["head"], 18),
        tilt=pose["head"],
        wall=52 * sin(radians(23)) + 58 * sin(radians(68)) + 5,
    )


def ends(side):
    leg, arm = side
    a, b = (leg[-1], arm[-1])
    return ((a + [-4, -2, 0], a + [15, -2, 0], 5), (b + [0, -4, 0], b + [0, 9, 0], 5))


def measure(c, floor=0, wall=None):
    if wall is None:
        wall = c["wall"]
    feet, hands = ([], [])
    for side in c["sides"]:
        (a, b, r), (u, v, s) = ends(side)
        feet.append(round(float(min(a[1], b[1]) - r - floor), 4))
        hands.append(round(float(wall - max(u[0], v[0]) - s), 4))
    return dict(feet=feet, hands=hands)


def view(c, yaw=0, profile=False):
    a = radians(yaw)
    M = np.array([[cos(a), 0, -sin(a)], [0, -1, 0], [sin(a), 0, cos(a)]])
    scale = 8 if profile else 1.8
    focus = c["head"] if profile else np.array([10.0, 88.0, 0.0])

    def cam(p):
        return M @ (p - focus) * scale + [135, 240, 0]

    img = np.full((480, 270, 3), (20, 26, 40), np.uint8)
    depth = np.full((480, 270), -np.inf)
    img[::42, :] = img[:, ::42] = (29, 39, 56)
    if not profile:
        img[round(cam(np.zeros(3))[1]) :] = (41, 55, 68)
        if abs(cos(a)) > 0.999 and abs(cam(np.array([c["wall"], 0, 0]))[0] - 135) < 134:
            x = round(cam(np.array([c["wall"], 0, 0]))[0])
            img[28:398, x : x + 1] = (220, 148, 78)

    def piece(p, q, r, color):
        u, v = (cam(p), cam(q))
        radii = np.broadcast_to(np.asarray(r, float), 3) * scale
        inv = M @ np.diag(radii ** (-2)) @ M.T
        margin = max(radii) + 1
        x0, y0 = np.maximum(0, np.floor(np.minimum(u, v)[:2] - margin).astype(int))
        x1, y1 = np.minimum(
            [270, 480], np.ceil(np.maximum(u, v)[:2] + margin).astype(int)
        )
        if x1 <= x0 or y1 <= y0:
            return
        y, x = np.mgrid[y0:y1, x0:x1]
        dx, dy, dz = v - u
        h = dx * dx + dy * dy
        if h < 1e-09:
            t = float(dz > 0)
        else:
            t0 = ((x - u[0]) * dx + (y - u[1]) * dy) / h
            dist2 = (x - u[0] - dx * t0) ** 2 + (y - u[1] - dy * t0) ** 2
            t = np.clip(
                t0
                + dz
                * np.sqrt(np.maximum(0, radii[0] ** 2 - dist2) / (h * (h + dz * dz))),
                0,
                1,
            )
        X, Y = (x - u[0] - dx * t, y - u[1] - dy * t)
        b = X * inv[0, 2]
        disc = b * b - inv[2, 2] * (inv[0, 0] * X * X + inv[1, 1] * Y * Y - 1)
        Z = (np.sqrt(np.maximum(0, disc)) - b) / inv[2, 2]
        z = u[2] + dz * t + Z
        region = np.s_[y0:y1, x0:x1]
        m = (disc >= 0) & (z > depth[region])
        depth[region][m] = z[m]
        light = 0.73 + 0.21 * Z / radii[2] - 0.16 * X / radii[0] - 0.2 * Y / radii[1]
        img[region][m] = np.clip(light[m, None] * color, 0, 255)

    def ball(p, r, color):
        piece(p, p, r, color)

    skin = (238, 176, 124)
    dark = (58, 42, 55)
    h, k = (c["shoulder"], c["hip"])
    if not profile:
        for i, side in enumerate(c["sides"]):
            color = ((77, 144, 182), (85, 207, 191))[i]
            for chain, radii in zip(side, ((9, 6), (6, 5))):
                for p, q, r in zip(chain, chain[1:], radii):
                    piece(p, q, r, color)
                ball(chain[1], radii[1] + 1, (247, 185, 94))
            for p, q, r in ends(side):
                piece(p, q, r, skin)
        ball(k, (12, 11, 17), (82, 110, 157))
        piece(k, h, 10, (99, 130, 166))
        ball(0.72 * h + 0.28 * k, (13, 18, 19), (127, 157, 196))
        piece(h - [0, 0, 17], h + [0, 0, 17], 6, (127, 157, 196))
    center = c["head"]
    piece(h, center, 6, skin)
    ang = radians(c["tilt"])

    def face(x, y, z=0):
        return center + [x * cos(ang) + y * sin(ang), y * cos(ang) - x * sin(ang), z]

    ball(center, (10, 12, 8.7), skin)
    ball(face(-2, 3), (9.4, 10.4, 9.1), dark)
    piece(face(2, -5), face(6, -8), 4.6, skin)
    piece(face(9, 2), face(12, -2), 1.65, skin)
    piece(face(10, -5, -2), face(10, -5, 2), 0.55, (127, 56, 60))
    for s in (-1, 1):
        ball(face(0, -1, s * 8.4), (1.9, 3, 1.2), skin)
        ball(face(8.5, 1, s * 4.1), 1.05, dark)
        piece(face(8, 3, s * 5), face(9, 3, s * 2), 0.65, dark)
    return Image.fromarray(img)


if __name__ == "__main__":
    data = {}
    for name, pose in POSES.items():
        c = model(pose)
        data[name] = measure(c)
        print(name, data[name])
        for ang in (0, 45, 90):
            view(c, ang).save(BASE / f"{name}-{ang}.png")
    view(model(POSES["standing"]), profile=True).save(BASE / "profile.png")
    (BASE / "contacts.json").write_text(json.dumps(data, indent=2), encoding="utf8")
