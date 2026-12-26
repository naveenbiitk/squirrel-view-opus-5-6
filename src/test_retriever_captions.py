"""Captions need no Blender to be checked."""
import ast
import unittest
from pathlib import Path
from retriever_captions import CAPTIONS, FADE, ffmpeg_filter, srt
from retriever_motion import FPS, FRAMES


def cuts():
    """The shot list, read from the camera module's source: importing it needs Blender."""
    tree = ast.parse((Path(__file__).parent/'retriever_camera.py').read_text())
    return next(ast.literal_eval(n.value) for n in tree.body
                if isinstance(n, ast.Assign) and n.targets[0].id == 'CUTS')


CUTS = cuts()


class Captions(unittest.TestCase):
    def test_one_per_shot_and_inside_it(self):
        starts = [k/FPS for k, _, _ in CUTS] + [FRAMES/FPS]
        self.assertEqual(len(CAPTIONS), len(CUTS))
        for (a, b, text), shot, nxt in zip(CAPTIONS, starts, starts[1:]):
            self.assertGreater(a, shot + .2, text)            # never across a cut
            self.assertLess(b, nxt - .1, text)
            self.assertGreater(b - a, 2*FADE + 1.2, text)      # long enough to read
            self.assertLessEqual(max(map(len, text.split('\n'))), 28, text)
            self.assertLessEqual(text.count('\n'), 1, text)

    def test_outputs(self):
        graph, out = ffmpeg_filter(2)
        self.assertEqual(out, f'[v{len(CAPTIONS)}]')
        self.assertEqual(graph.count('overlay='), len(CAPTIONS))
        self.assertEqual(srt().count(' --> '), len(CAPTIONS))


if __name__ == '__main__':
    unittest.main()
