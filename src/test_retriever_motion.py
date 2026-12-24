"""No images, Blender or third-party packages needed for these checks."""
import math
import unittest
from retriever_motion import (CONTACT, FPS, FRAMES, LEGS, PICK_HEIGHT, PICK_POINT,
                              GRIP, PICK_PITCH, RADIUS, anchor, foot, ground,
                              rolling_ball, route)


class Motion(unittest.TestCase):
    def test_path(self):
        old = route(0.)
        for frame in range(FRAMES):
            pose = route(frame/FPS)
            self.assertLess(math.dist(pose[:2], old[:2]), .055, frame)
            self.assertLess(abs(pose[2] - old[2]), .072, frame)
            old = pose
        for t in (6.2, 22.):
            self.assertGreater(math.dist(route(t)[:2], route(t+.1)[:2]), .065)

    def test_plants(self):
        for leg in LEGS:
            last = foot(0., leg)
            count = 0
            for f in range(FRAMES*2):
                t = f/(2*FPS)
                p = foot(t, leg)
                self.assertLess(math.dist(p[:3], last[:3]), .095, (leg, t))
                self.assertLess(math.dist(p[:2], anchor(t, leg)[:2]), .265, (leg, t))
                if last[-1] and p[-1]:
                    self.assertLess(math.dist(last[:4], p[:4]), 1e-7, (leg, t))
                    self.assertGreaterEqual(p[2]+1e-8, ground(*p[:2])+.05)
                    count += 1
                last = p
            self.assertGreater(count, FRAMES)

    def test_ball(self):
        self.assertEqual(rolling_ball(CONTACT-1/FPS)[0], PICK_POINT)
        z = PICK_HEIGHT - GRIP[0]*math.sin(PICK_PITCH) + GRIP[2]*math.cos(PICK_PITCH)
        self.assertAlmostEqual(z, RADIUS)
        old, theta = rolling_ball(0)
        for f in range(1, 509):
            new, angle = rolling_ball(f/FPS)
            self.assertAlmostEqual(math.dist(old, new), RADIUS*(angle-theta))
            old, theta = new, angle


if __name__ == '__main__':
    unittest.main()
