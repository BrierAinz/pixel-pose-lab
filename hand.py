"""Signed distance hand model. One unit spans the palm. Positive gaps mean separation."""

import argparse, json
from pathlib import Path
import numpy as np
from PIL import Image

PARTS = ["palm", "index", "middle", "ring", "little", "thumb", "target"]
OBJ = 6
FINGERS = {
    "index": ((0.37, 1.0, 0.0), (0.47, 0.29, 0.2), 0.13, 0.105),
    "middle": ((0.12, 1.05, 0.03), (0.52, 0.33, 0.21), 0.133, 0.108),
    "ring": ((-0.13, 1.0, 0.02), (0.48, 0.31, 0.21), 0.127, 0.103),
    "little": ((-0.36, 0.9, -0.02), (0.37, 0.22, 0.19), 0.112, 0.09),
}
LIMITS = (95, 110, 80)
COLORS = np.array(
    [
        [150, 150, 160],
        [230, 90, 80],
        [240, 190, 70],
        [90, 190, 110],
        [80, 150, 230],
        [190, 90, 200],
        [120, 85, 60],
    ],
    np.uint8,
)


def smooth_union(a, b, k):
    h = np.maximum(k - np.abs(a - b), 0) / k
    return np.minimum(a, b) - h * h * k / 4


def capsule(p, a, b, ra, rb):
    ab = b - a
    t = np.clip((p - a) @ ab / (ab @ ab), 0, 1)
    return (
        np.linalg.norm(p - a - t[..., None] * ab, axis=-1) - (ra + (rb - ra) * t),
        t,
    )


class Hand:
    def __init__(
        self,
        radius=0.17,
        center=None,
        axis=(1, 0.12, 0),
        pressure=0.012,
        close=True,
        length=0.86,
        shape="cylinder",
    ):
        if shape not in ("cylinder", "sphere") or radius <= 0:
            raise ValueError("Choose a cylinder or sphere with positive radius")
        self.shape = shape
        self.length = length
        self.radius, self.pressure = (radius, pressure)
        self.axis = np.array(axis, float) / np.linalg.norm(axis)
        self.center = np.array(
            center if center is not None else (0, 0.86, -(0.15 + radius)), float
        )
        self.chains, self.angles = ({}, {})
        for n, (base, lengths, r0, r1) in FINGERS.items():
            self._finger(n, np.array(base), np.array(lengths) * length, r0, r1, close)
        self._thumb(close)

    def target(self, p):
        v = p - self.center
        if self.shape == "sphere":
            return np.linalg.norm(v, axis=-1) - self.radius
        return (
            np.linalg.norm(v - (v @ self.axis)[..., None] * self.axis, axis=-1)
            - self.radius
        )

    def _touches(self, a, b, ra, rb, minimum=0.0):
        t = np.linspace(minimum, 1, 15)[:, None]
        return (self.target(a + (b - a) * t) - (ra + (rb - ra) * t[:, 0])).min()

    def _finger(self, n, p, lengths, r0, r1, close):
        radii = np.linspace(r0, r1, 4)
        points, total, angs = ([p], 0.0, [])
        for i, l in enumerate(lengths):
            best = 0
            for g in range(0, LIMITS[i] + 1) if close else [8]:
                a = np.radians(total + g)
                q = points[-1] + l * np.array([0, np.cos(a), -np.sin(a)])
                if (
                    close
                    and self._touches(points[-1], q, radii[i], radii[i + 1], 0.35)
                    < -self.pressure
                ):
                    break
                best = g
            total += best
            a = np.radians(total)
            points.append(points[-1] + l * np.array([0, np.cos(a), -np.sin(a)]))
            angs.append(best)
        self.chains[n] = (np.array(points), radii)
        self.angles[n] = angs

    def _thumb(self, close):
        base, lengths = (
            np.array([0.36, 0.22, -0.1]),
            np.array((0.46, 0.36, 0.27)) * (0.4 + 0.6 * self.length),
        )
        radii = np.array([0.18, 0.155, 0.15, 0.125])

        def points(v):
            out = [base]
            for i, l in enumerate(lengths):
                y, z = (v[2 * i], v[2 * i + 1])
                d = np.array([np.sin(y) * np.cos(z), np.cos(y) * np.cos(z), np.sin(z)])
                out.append(out[-1] + l * d)
            return np.array(out)

        if not close:
            self.chains["thumb"] = (
                points([0.75, -0.35, 0.6, -0.3, 0.45, -0.25]),
                radii,
            )
            return
        bone = {n: c[0] for n, c in self.chains.items()}
        goal = (bone["index"][2] + bone["middle"][2]) / 2

        def cost(v):
            q = points(v)
            t = np.linspace(0, 1, 9)[:, None]
            m, r, segment = ([], [], [])
            for i in range(3):
                m.append(q[i] + (q[i + 1] - q[i]) * t)
                r.append(radii[i] + (radii[i + 1] - radii[i]) * t[:, 0])
                segment += [i] * 9
            m, r, segment = (np.concatenate(m), np.concatenate(r), np.array(segment))
            d = np.minimum(self._fingers(m), self.target(m)) - r
            penetration = np.minimum(d[segment > 0] + self.pressure, 0)
            tip = abs(d[-1] + self.pressure / 2)
            d1, d2, d3 = (np.diff(q, axis=0).T / lengths).T
            crease = max(0, 0.35 - d1 @ d2) + max(0, 0.45 - d2 @ d3)
            return (
                60 * (penetration**2).sum()
                + 6 * tip
                + 1.2 * np.linalg.norm(q[-1] - goal)
                + 3 * crease
            )

        rng = np.random.default_rng(7)
        population = rng.uniform([-1.4, -1.5] * 3, [1.4, 0.3] * 3, (90, 6))
        score = np.array([cost(v) for v in population])
        for _ in range(130):
            i = rng.integers(0, 90, (3, 90))
            trial = np.where(
                rng.random((90, 6)) < 0.85,
                population[score.argmin()] * 0.4
                + population[i[0]] * 0.6
                + 0.6 * (population[i[1]] - population[i[2]]),
                population,
            )
            nn = np.array([cost(v) for v in trial])
            ok = nn < score
            population[ok], score[ok] = (trial[ok], nn[ok])
        self.chains["thumb"] = (points(population[score.argmin()]), radii)

    def _finger_sdf(self, p, n):
        q, r = self.chains[n]
        d = capsule(p, q[0], q[1], r[0], r[1])[0]
        for i in (1, 2):
            d = smooth_union(d, capsule(p, q[i], q[i + 1], r[i], r[i + 1])[0], 0.035)
        return d

    def _fingers(self, p):
        return np.min([self._finger_sdf(p, n) for n in FINGERS], axis=0)

    def _palm(self, p):
        wrist = np.array([0.02, 0.02, 0.0])
        d = capsule(p, np.array([0.03, -1.6, 0.0]), wrist, 0.27, 0.22)[0]
        for n, (b, _, r, _) in FINGERS.items():
            b = np.array(b)
            d = smooth_union(
                d, capsule(p, wrist + [b[0] * 0.55, 0, 0], b, 0.17, r + 0.012)[0], 0.12
            )
        d = smooth_union(
            d,
            capsule(
                p, np.array([0.2, 0.12, -0.08]), self.chains["thumb"][0][1], 0.17, 0.14
            )[0],
            0.1,
        )
        return smooth_union(
            d,
            capsule(
                p,
                np.array([-0.26, 0.15, -0.07]),
                np.array([-0.33, 0.65, -0.06]),
                0.15,
                0.12,
            )[0],
            0.1,
        )

    def fields(self, p):
        return np.stack(
            [self._palm(p)]
            + [self._finger_sdf(p, n) for n in PARTS[1:6]]
            + [self.target(p)],
            -1,
        )

    def total(self, p):
        return self.fields(p).min(-1)

    def measure(self):
        """Return signed gaps as percentages of palm width."""
        out = {}
        for n, (q, r) in self.chains.items():
            t = np.linspace(0, 1, 40)[:, None]
            seg = [
                (
                    self.target(q[i] + (q[i + 1] - q[i]) * t)
                    - (r[i] + (r[i + 1] - r[i]) * t[:, 0])
                ).min()
                for i in range(3)
            ]
            out[n] = {
                "target_%": round(100 * float(min(seg)), 1),
                "phalanges_%": [round(100 * float(s), 1) for s in seg],
            }
            if n in self.angles:
                out[n]["degrees"] = self.angles[n]
        q, r = self.chains["thumb"]
        t = np.linspace(0, 1, 40)[:, None]
        m = np.concatenate([q[i] + (q[i + 1] - q[i]) * t for i in (1, 2)])
        rr = np.concatenate([r[i] + (r[i + 1] - r[i]) * t[:, 0] for i in (1, 2)])
        s = np.linspace(-0.35, 0.35, 40)[:, None]
        side = np.array([0, 0, 1.0]) - self.axis[2] * self.axis
        edge = self.center + s * self.axis + self.radius * side / np.linalg.norm(side)
        if self.shape == "sphere":
            # Sample the surface, including the pole facing the palm.
            z = np.linspace(-1, 1, 4097)
            a = np.arange(z.size) * np.pi * (3 - np.sqrt(5))
            r_xy = np.sqrt(1 - z * z)
            edge = self.center + self.radius * np.stack(
                (r_xy * np.cos(a), r_xy * np.sin(a), z), -1
            )
        out["palm"] = {"target_%": round(100 * float(self._palm(edge).min()), 1)}
        out["thumb"]["fingers_%"] = round(100 * float((self._fingers(m) - rr).min()), 1)
        return out


def rotation(yaw, pitch, roll):
    y, p, r = np.radians([yaw, pitch, roll])
    Y = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    P = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
    R = np.array([[np.cos(r), -np.sin(r), 0], [np.sin(r), np.cos(r), 0], [0, 0, 1]])
    return R @ P @ Y


def trace(
    hand,
    width=270,
    height=480,
    scale=70,
    center=(135, 240),
    yaw=0,
    pitch=0,
    roll=0,
    mirror=False,
    length=(1.3, 0.9),
):
    base = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]], float)
    M = rotation(yaw, pitch, roll) @ base
    focus = np.array([0, 0.8, -0.15])
    xs, ys = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)
    u = (xs - center[0]) / scale * (-1 if mirror else 1)
    v = -(ys - center[1]) / scale
    o = focus + u[..., None] * M[0] + v[..., None] * M[1] + 3 * M[2]
    o, d = (o.reshape(-1, 3), -M[2])
    t = np.zeros(len(o))
    active = np.ones(len(o), bool)
    touches = np.zeros(len(o), bool)

    def field(p):
        c = hand.fields(p)
        a = (p - hand.center) @ hand.axis
        if hand.shape == "cylinder":
            c[..., OBJ] = np.maximum(
                c[..., OBJ], np.maximum(a - length[0], -a - length[1])
            )
        return c

    for _ in range(70):
        i = np.flatnonzero(active)
        if not len(i):
            break
        s = field(o[i] + t[i, None] * d).min(-1)
        t[i] += s * 0.9
        touches[i[s < 0.002]] = True
        active[i[(s < 0.002) | (t[i] > 6)]] = False
    p = o + t[:, None] * d
    ids = np.full(len(o), -1)
    nor = np.zeros((len(o), 3))
    ao = np.ones(len(o))
    k = np.flatnonzero(touches)
    ids[k] = field(p[k]).argmin(-1)
    e = 0.004
    nor[k] = np.stack(
        [field(p[k] + e * a).min(-1) - field(p[k] - e * a).min(-1) for a in np.eye(3)],
        -1,
    )
    nor[k] /= np.linalg.norm(nor[k], axis=1, keepdims=True) + 1e-09
    ao[k] = np.clip(field(p[k] + 0.11 * nor[k]).min(-1) / 0.11, 0, 1)
    f = lambda a: a.reshape(height, width, *a.shape[1:])
    npant = nor @ M.T
    if mirror:
        npant[:, 0] *= -1
    return dict(
        ids=f(ids),
        depth=f(np.where(touches, t, np.inf)),
        normal=f(npant),
        ao=f(ao),
        point=f(p),
        M=M,
        scale=scale,
    )


def outlines(g):
    ids, z = (g["ids"], g["depth"])
    outside, inside = (np.zeros(ids.shape, bool), np.zeros(ids.shape, bool))
    for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        vi, vz = (np.roll(ids, (dy, dx), (0, 1)), np.roll(z, (dy, dx), (0, 1)))
        outside |= (ids < 0) & (vi >= 0)
        with np.errstate(invalid="ignore"):
            inside |= (
                (ids >= 0)
                & (vi >= 0)
                & (z > vz)
                & (
                    (ids != vi) & ((z - vz > 0.03) | (ids > 0) & (vi > 0))
                    | (z - vz > 0.16)
                )
            )
    for m in (outside, inside):
        m[[0, -1]] = False
        m[:, [0, -1]] = False
    return (outside, inside)


def marks(hand, g):
    nail, crease = (np.zeros(g["ids"].shape, bool), np.zeros(g["ids"].shape, bool))
    for j, n in enumerate(PARTS[1:6], 1):
        m = g["ids"] == j
        if not m.any():
            continue
        p, (q, r) = (g["point"][m], hand.chains[n])
        axis = (q[3] - q[2]) / np.linalg.norm(q[3] - q[2])
        previous = (q[2] - q[1]) / np.linalg.norm(q[2] - q[1])
        back = previous - previous @ axis * axis
        if np.linalg.norm(back) < 0.05:
            back = np.array([0, 0, 1.0]) - axis[2] * axis
        back /= np.linalg.norm(back)
        side = np.cross(axis, back)
        v = p - q[3]
        a, b, c = (v @ axis, v @ side, v @ back)
        nail[m] = (c > 0.25 * r[3]) & (
            ((a - 0.1 * r[3]) / (0.85 * r[3])) ** 2 + (b / (0.72 * r[3])) ** 2 < 1
        )
        for i in (1, 2):
            e0 = (q[i] - q[i - 1]) / np.linalg.norm(q[i] - q[i - 1])
            e1 = (q[i + 1] - q[i]) / np.linalg.norm(q[i + 1] - q[i])
            w = p - q[i]
            bis = (e0 + e1) / np.linalg.norm(e0 + e1)
            outside = e0 - e1
            if np.linalg.norm(outside) > 0.1:
                crease[m] |= (
                    (abs(w @ bis) < 0.55 / g["scale"])
                    & (w @ outside > 0)
                    & (
                        abs(w @ np.cross(bis, outside / np.linalg.norm(outside)))
                        < 0.55 * r[i]
                    )
                )
    return (nail, crease)


def sheet_guia(hand, g):
    ids = g["ids"]
    h = ids >= 0
    background = np.full((*ids.shape, 3), 24, np.uint8)
    parts = background.copy()
    parts[h] = COLORS[ids[h]]
    light = g["normal"] @ (np.array([-0.5, 0.65, 0.6]) / 1.02)
    shade = np.digitize(light * 0.75 + g["ao"] * 0.35, [0.25, 0.62])
    shades = background.copy()
    shades[h] = np.array([[90, 60, 70], [170, 120, 110], [240, 200, 170]], np.uint8)[
        shade[h]
    ]
    depth = background.copy()
    z = g["depth"]
    zz = (z - z[h].min()) / np.ptp(z[h])
    depth[h] = (255 - 200 * zz[h])[:, None]
    f, d = outlines(g)
    nail, pl = marks(hand, g)
    lin = np.full((*ids.shape, 3), 245, np.uint8)
    lin[pl] = (220, 120, 90)
    lin[nail] = (250, 210, 200)
    lin[f | d] = 20
    return Image.fromarray(np.concatenate([parts, shades, depth, lin], 1))


if __name__ == "__main__":
    a = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    a.add_argument("output", type=Path)
    a.add_argument("--radius", type=float, default=0.17, help="object radius")
    a.add_argument("--scale", type=float, default=100, help="pixels per palm width")
    for n in ("yaw", "pitch", "roll"):
        a.add_argument("--" + n, type=float, default=0)
    a.add_argument("--mirror", action="store_true")
    a.add_argument("--center", type=float, nargs=2, default=(135, 240))
    a.add_argument("--shape", choices=["cylinder", "sphere"], default="cylinder")
    o = a.parse_args()
    m = Hand(o.radius, shape=o.shape)
    sheet_guia(
        m,
        trace(
            m,
            scale=o.scale,
            yaw=o.yaw,
            pitch=o.pitch,
            roll=o.roll,
            mirror=o.mirror,
            center=o.center,
        ),
    ).save(o.output)
    print(json.dumps(m.measure(), ensure_ascii=False, indent=1))


class Contact(Hand):
    def __init__(self, pose, pressure):
        if (
            pose not in ("palm", "pen", "hold", "sphere", "edge")
            or not 0 <= pressure <= 1
        ):
            raise ValueError((pose, pressure))
        self.pose = pose
        super().__init__(close=False, pressure=0.012 * pressure)
        self.center = np.array(
            dict(
                palm=(0, 1, -0.28),
                pen=(0.49, 1, -0.32),
                hold=(0, 1.36, -0.38),
                sphere=(0, 1.36, -0.67),
                edge=(0, 1.32, -0.24),
            )[pose]
        )
        self.axis = np.array([0.0, 1.0, 0.0] if pose == "pen" else [1.0, 0.0, 0.0])
        self.supports = ("index", "thumb") if pose == "pen" else tuple(FINGERS)
        if pose == "palm":
            self.supports += ("thumb",)
        self.angles.clear()
        for i, (n, (q, r)) in enumerate(self.chains.items()):
            thumb = n == "thumb"
            lengths = np.linalg.norm(np.diff(q, axis=0), axis=1)
            direction = (
                np.array([0.91, 0.11, -0.69] if pose == "pen" else [0.9, 0.6, 0.26])
                if thumb
                else np.full(3, (1.5 - i) * 0.055)
            )
            if pose == "pen" and (not thumb):
                direction[:] = 0.105 if i == 0 else -0.15

            def chain(a):
                g = a + np.array([0, 0.16, 0.27]) * (1 - 0.65 * pressure) + 0.015 * i
                step = np.stack(
                    [
                        np.sin(direction) * np.cos(g),
                        np.cos(direction) * np.cos(g),
                        -np.sin(g),
                    ],
                    1,
                )
                return np.vstack([q[0], q[0] + np.cumsum(step * lengths[:, None], 0)])

            if n in self.supports:
                lo, hi = (-0.45, 1.18)
                for _ in range(24):
                    a = (lo + hi) / 2
                    if self._distance(chain(a), r) < -self.pressure:
                        hi = a
                    else:
                        lo = a
                self.chains[n] = (chain(lo), r)
            else:
                self.chains[n] = (
                    chain(0.15 + 0.16 * pressure if not thumb else -0.1),
                    r,
                )
        if pose in ("pen", "hold", "sphere"):
            self._oppose()
            if "thumb" not in self.supports:
                self.supports += ("thumb",)

    def _oppose(self):
        q, r = self.chains["thumb"]
        l = np.linalg.norm(np.diff(q, axis=0), axis=1)
        if self.pose == "pen":
            goal = self.center + [0.067 + r[-1] - self.pressure, -0.14, 0]
        elif self.pose == "sphere":
            normal = np.array([0.84, -0.46, 0.3])
            goal = self.center + normal / np.linalg.norm(normal) * (
                0.55 + r[-1] - self.pressure
            )
        else:
            goal = np.array([0.46, 1.0, -0.28])
            for _ in range(6):
                goal[1] += (self.target(goal) - r[-1] + self.pressure) / 0.95
        delta = goal - q[0]
        distance = np.linalg.norm(delta)
        u = delta / distance
        exterior = np.array([1.0, 0.0, 1.15 if self.pose == "pen" else 0.0])
        v = exterior - u * (u @ exterior)
        v /= np.linalg.norm(v)
        lo, hi = (0.0, np.pi * 0.75)
        for _ in range(32):
            ang = np.array([1.0, 0.0, -1.0]) * (lo + hi) / 2
            a, b = (l @ np.cos(ang), l @ np.sin(ang))
            if np.hypot(a, b) > distance:
                lo = ang[0]
            else:
                hi = ang[0]
        ang -= np.arctan2(b, a)
        steps = l[:, None] * (np.cos(ang)[:, None] * u + np.sin(ang)[:, None] * v)
        self.chains["thumb"] = (np.vstack([q[0], q[0] + np.cumsum(steps, axis=0)]), r)

    def target(self, p):
        v = p - self.center
        if self.pose == "palm":
            return v[..., 2]
        if self.pose == "edge":
            w = np.stack([-v[..., 1], v[..., 2]], -1) + 0.045
            return (
                np.linalg.norm(np.maximum(w, 0), axis=-1)
                + np.minimum(w.max(-1), 0)
                - 0.045
            )
        if self.pose == "pen":
            return np.linalg.norm(v[..., [0, 2]], axis=-1) - 0.067
        if self.pose == "sphere":
            return np.linalg.norm(v, axis=-1) - 0.55
        return capsule(
            p, self.center - [0.53, 0, 0], self.center + [0.55, 0, 0], 0.185, 0.22
        )[0]

    def _distance(self, q, r):
        t = np.linspace(0, 1, 81)
        pts = q[:-1, None, :] + t[None, :, None] * np.diff(q, axis=0)[:, None, :]
        return float((self.target(pts) - r[:-1, None] - np.diff(r)[:, None] * t).min())

    def measure(self):
        """Return signed gaps as percentages of palm width."""
        return {
            n: {"target_%": round(self._distance(q, r) * 100, 3)}
            for n, (q, r) in self.chains.items()
        }


def contact(pose, pressure=0.5):
    return Contact(pose, pressure)
