"""No images, Blender or third-party packages needed for these checks."""
import math
import unittest
from retriever_motion import (CONTACT, FPS, FRAMES, HIPS, LEGS, NECK, NECK_REST, PICK_HEIGHT,
                              PICK_POINT, GRIP, PICK_PITCH, PICK_REACH, RADIUS, SKULL, anchor,
                              beats, bow, carriage, foot, ground, rolling_ball, route, skull,
                              swing, trunk)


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

    def test_grip_pose(self):
        # The ball is solved from this pose, so nothing may be added to it.
        pose = carriage(CONTACT)
        self.assertEqual(pose.pick, (1., 1., 1.))
        for value, exact in zip((*pose.head[:2], pose.head[2]+pose.rise, *pose.look),
                                (PICK_REACH, 0., PICK_HEIGHT, 0., PICK_PITCH, 0.)):
            self.assertAlmostEqual(value, exact, 9)

    def test_neck(self):
        # It swings and bends. It must not telescope, least of all in a bow.
        for f in range(2*FRAMES):
            pose = carriage(f/FPS/2)
            x, z = trunk(NECK, pose.lean)
            size = math.dist(pose.head, (x, 0., z))/NECK_REST
            self.assertGreater(size, .88, f/2)
            self.assertLess(size, 1.12, f/2)

    def test_bow(self):
        lean = bow(CONTACT)[0]
        # The forehand goes down, the rump does not.
        self.assertGreater(NECK[1]-trunk(NECK, lean)[1], .08)
        self.assertLess(abs(HIPS[1]-trunk(HIPS, lean)[1]), .02)
        self.assertGreaterEqual(trunk((-.55, .60), lean)[1], .60)
        # The head leads on the way down, the shoulders on the way up.
        for t in (9.2, 12., 16.2, 17.4):
            trunk_share, neck_share, _ = map(sum, zip(*beats(t)))
            self.assertGreater(neck_share, trunk_share+.05, t)

    def test_bow_is_smooth(self):
        def pose(f):
            lean, neck = bow(f/FPS)[:2]
            return (*trunk((.236, .726), lean), *skull(lean, neck))
        for f in range(FRAMES):
            a, b, c = map(pose, (f-1, f, f+1))
            for i, limit in ((0, .0016), (2, .0052)):  # 1.4 and 4.7 m/s2
                bend = math.hypot(*(a[j]-2*b[j]+c[j] for j in (i, i+1)))
                self.assertLess(bend, limit, (f, i))

    def test_gait_has_no_bow(self):
        for f in range(FRAMES):
            t = f/FPS
            if 8.7 < t < 12.56 or 15.5 < t < 17.96:
                continue
            lean, neck, sniff, pick = bow(t)
            self.assertEqual(lean, (0., 0., 0.), f)
            self.assertEqual(sniff+pick, (0.,)*6, f)
            if t < 8.7 or t > 18.5:
                self.assertAlmostEqual(math.dist(skull(lean, neck), SKULL), 0.)
                self.assertEqual(swing(t), 0., f)


if __name__ == '__main__':
    unittest.main()
