"""Build settings for Retriever View. No Blender imports required."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Quality:
    height_16_9: int
    motion: int
    detail: int
    minimum: int
    threshold: float
    bounces: tuple
    depth: str


PRESETS = {
    'preview': Quality(540, 16, 16, 4, .06, (3, 1, 2), '8'),
    'social': Quality(1080, 64, 128, 8, .018, (6, 2, 3), '8'),
    'cinematic': Quality(1080, 256, 256, 32, .008, (10, 4, 5), '16'),
}
CLOSE_UPS = {'pumpkin close', 'pickup close', 'homecoming'}


@dataclass(frozen=True)
class Settings:
    layout: str
    quality: str
    scale: int
    override: int | None
    persistent: bool

    @classmethod
    def read(cls, env):
        layout = env.get('FORMAT', 'vertical')
        quality = env.get('QUALITY', 'social')
        if layout not in ('vertical', 'landscape'):
            raise ValueError('FORMAT must be vertical or landscape')
        if quality not in PRESETS:
            raise ValueError('QUALITY must be preview, social or cinematic')
        scale = env.get('FILM_SCALE', '1')
        if scale not in ('1', '2'):
            raise ValueError('FILM_SCALE must be 1 or 2')
        cap = env.get('RETRIEVER_SAMPLES')
        if cap is not None and (not cap.isdecimal() or not 1 <= int(cap) <= 2**24):
            raise ValueError('RETRIEVER_SAMPLES must be an integer from 1 to 16777216')
        cache = env.get('RETRIEVER_PERSISTENT', '1')
        if cache not in ('0', '1'):
            raise ValueError('RETRIEVER_PERSISTENT must be 0 or 1')
        return cls(layout, quality, int(scale), int(cap) if cap else None, cache == '1')

    @property
    def preset(self):
        return PRESETS[self.quality]

    @property
    def size(self):
        short = self.preset.height_16_9 * self.scale
        long = short * 16 // 9
        return (short, long) if self.layout == 'vertical' else (long, short)

    def samples(self, shot):
        if self.override is not None:
            return self.override
        return self.preset.detail if shot in CLOSE_UPS else self.preset.motion
