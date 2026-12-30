import unittest
from functools import lru_cache
import numpy as np
from hand import Hand, trace, PARTS
from draw import draw

hand = lru_cache(None)(Hand)


class GripTests(unittest.TestCase):
    def check_grip(self, radius):
        m = hand(radius).measure()
        for n in PARTS[1:5]:
            self.assertTrue(-3 <= m[n]["target_%"] <= 0.5, (n, m[n]))
        self.assertTrue(-4 <= m["thumb"]["fingers_%"] <= 2, m["thumb"])
        self.assertGreaterEqual(m["thumb"]["target_%"], -3)
        self.assertTrue(-4 <= m["palm"]["target_%"] <= 4, m["palm"])

    def test_rod_thin(self):
        self.check_grip(0.11)

    def test_medium_rod(self):
        self.check_grip(0.15)

    def test_rod_thick(self):
        self.check_grip(0.2)

    def test_clear_left_edge(self):
        a = np.asarray(
            draw(
                hand(0.15),
                scale=50,
                mirror=True,
                width=170,
                height=200,
                center=(82, 100),
            )[0]
        )[..., 3]
        self.assertFalse(a[:, 0].any(), "hand must clear the left edge")

    def test_open_hand_clearance(self):
        m = Hand(0.15, close=False).measure()
        self.assertGreater(m["middle"]["phalanges_%"][2], 5)

    def test_repeatable_view(self):
        m = hand(0.15)
        g = trace(m, scale=50, width=170, height=200, center=(82, 100), mirror=True)
        self.assertEqual(set(np.unique(g["ids"])) - {-1}, set(range(7)))
        a, b = (np.asarray(draw(m, scale=50, mirror=True)[0]) for _ in range(2))
        self.assertTrue((a == b).all())
        self.assertLessEqual(len(np.unique(a[a[..., 3] > 0], axis=0)), 16)


class SurfaceTests(unittest.TestCase):
    def test_sphere(self):
        h = Hand(0.32, shape="sphere", close=False)
        self.assertAlmostEqual(h.target(h.center + h.axis * 0.52), 0.20)
        self.assertAlmostEqual(
            Hand(0.32, close=False).target(h.center + h.axis * 0.52), -0.32
        )
        self.assertTrue(np.isfinite(h.measure()["palm"]["target_%"]))

    def test_body(self):
        import body, poses

        for name, p in body.POSES.items():
            c = body.model(p)
            self.assertTrue(body.measure(c))
            self.assertEqual(body.view(c).size, (270, 480))
        for name in poses.POSES:
            c = poses.build(name)
            self.assertIn("margin", poses.measure(name, c))
            self.assertEqual(poses.view(name, c, 45).size, (270, 480))

    def test_round_contact(self):
        from hand import contact

        h = contact("sphere")
        self.assertTrue(all(abs(v["target_%"]) < 2 for v in h.measure().values()))


if __name__ == "__main__":
    unittest.main()
