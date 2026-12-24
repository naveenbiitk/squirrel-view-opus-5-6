"""Settings, GPU dispatch and interrupted sequence checks without Blender."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from retriever_render import prepare_frames, select_device
from retriever_settings import Settings


class Profiles(unittest.TestCase):
    def test_modes(self):
        default = Settings.read({})
        self.assertEqual(default.size,(1080,1920))
        self.assertEqual(default.samples('tracking return'),64)
        for shot in ('pumpkin close','pickup close','homecoming'):
            self.assertEqual(default.samples(shot),128)
        for layout in ('vertical','landscape'):
            for quality, short, cap in [('preview',540,16),('social',1080,64),
                                        ('cinematic',1080,256)]:
                for scale in (1,2):
                    p = Settings.read(dict(FORMAT=layout, QUALITY=quality, FILM_SCALE=str(scale)))
                    self.assertEqual(min(p.size), short*scale)
                    self.assertEqual(max(p.size), short*scale*16//9)
                    self.assertEqual(p.size[0]<p.size[1], layout=='vertical')
                    self.assertEqual(p.samples('ball POV'),cap)

    def test_override(self):
        p = Settings.read(dict(RETRIEVER_SAMPLES='4',RETRIEVER_PERSISTENT='0'))
        self.assertFalse(p.persistent)
        self.assertEqual(p.samples('pickup close'),4)
        self.assertEqual(p.samples('ball POV'),4)

    def test_invalid(self):
        for key,value in [('FORMAT','square'), ('QUALITY','draft'), ('FILM_SCALE','3'),
                          ('RETRIEVER_SAMPLES','0'), ('RETRIEVER_SAMPLES','-4'),
                          ('RETRIEVER_SAMPLES','x'), ('RETRIEVER_PERSISTENT','yes')]:
            with self.subTest(key=key,value=value), self.assertRaises(ValueError):
                Settings.read({key:value})


class Host(unittest.TestCase):
    def test_device(self):
        c = SimpleNamespace()
        gpu = SimpleNamespace(type='CUDA',name='Test',use=False)
        cpu = SimpleNamespace(type='CPU',name='CPU',use=True)
        prefs = SimpleNamespace(get_devices_for_type=lambda t: [gpu,cpu] if t=='CUDA' else [])
        self.assertIn('CUDA',select_device(c,prefs,'AUTO'))
        self.assertEqual((c.device,gpu.use,cpu.use),('GPU',True,False))
        select_device(c,prefs,'CUDA+CPU')
        self.assertTrue(cpu.use)
        with self.assertRaises(RuntimeError):
            select_device(c,prefs,'METAL')
        prefs.get_devices_for_type = lambda t: []
        select_device(c,prefs,'AUTO')
        self.assertEqual(c.device,'CPU')
        with self.assertRaises(ValueError):
            select_device(c,prefs,'unavailable')

    def test_interrupted_sequence(self):
        # Minimal PNG envelope for testing header, dimensions and end marker.
        envelope = bytes.fromhex('89504e470d0a1a0a 0000000d 49484452 00000438 00000780'
                                 ' 00000000 49454e44 ae426082')
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder/'f0000.png').write_bytes(envelope)
            (folder/'f0001.png').write_bytes(envelope[:-1])
            (folder/'f0002.png').write_bytes(b'')
            (folder/'f0003.png').write_bytes(envelope.replace(bytes.fromhex('0438'),b'xx'))
            self.assertEqual(prepare_frames(folder,range(5),1080,1920),1)
            self.assertTrue((folder/'f0000.png').exists())
            self.assertEqual(len(list(folder.glob('*.partial'))),3)


if __name__ == '__main__':
    unittest.main()
