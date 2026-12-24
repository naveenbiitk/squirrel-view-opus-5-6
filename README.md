# Cat View

`cat_view.mp4` is a 30-second, 1920 × 1080, 30 fps film: a snowy suburban house hung with Christmas lights, at blue hour on a December evening, seen through the eyes of a house cat.

Everything in it is made by the code in `src/`. There are no photos, scans, downloaded models, stock sounds or generative video/image/audio models.

This repository holds only the source. The film has to be rendered (see Rebuild); it has not been rendered at full size yet, only checked with numbers and with thumbnail test frames.

It is adapted from **Squirrel View** ([bobbercheng/squirrel-view-opus-5-6](https://github.com/bobbercheng/squirrel-view-opus-5-6)), a film of an oak wood through the eyes of a red squirrel. The pipeline, the way a performance is baked and then rendered and finished, and much of the machinery (the forelimb rig, the fisheye eye, the clean-up along the camera path, the synthesised sound) come from there; the animal, the place, the story and the sound are new.

## What happens

| Time | |
|---|---|
| 0.0 | Eyes open in a blanket-lined cat bed in the hall, by the front door: warm light, the Christmas tree out of focus, stolen glass ornaments in the bed. A sniff |
| 2.1 | Paws on the rim, out of the bed, to the door |
| 3.2 | Through the cat flap onto the porch, into the cold |
| 4.0 | A jump up onto the snow-capped porch rail, and along it: mini lights wound round the rail, icicle lights and coloured bulbs overhead |
| 7.9 | At the end of the rail: a look down at the yard, a crouch, a wiggle |
| 9.6 | The leap, in slow motion through the falling flakes, and the landing in powder |
| 12.9 | A trot across the lawn, leaving prints: past the snowman and the lit wire reindeer, over a sled buried in snow |
| 16.9 | A red glass ornament in the snow under the little spruce: sniffed, patted twice, hooked with a paw so that it rolls, taken in the mouth |
| 21.3 | The headlights of a car across the street come on, a dog barks behind the fence: frozen, pupils narrowing |
| 23.6 | The sprint home up the walk between the candy canes |
| 26.0 | Up the porch steps, through the flap, into the bed: the ornament joins the hoard |
| 28.4 | A last look out through the pane by the door at the lights and the snow, a slow blink, and the eyes close |

## How it is made

1. **Set and props**: Python/NumPy scripts and Blender node trees make the house with its porch, hall and cat bed, the yard under 17 cm of snow, trees, shrubs, the street and the neighbours' houses; 3,200 Christmas lights as real emissive bulbs on wires; snowman, reindeer, candy canes, sled, two Christmas trees, glass ornaments, the cat flap and a car; and the cat's forelimbs with 140,000 hairs each, its whiskers, chest and tail.
2. **Performance**: `film.py` bakes the cat's 30 seconds as one continuous take: eye path, gaze, focus, pupil, eyelids, forelimbs and footfalls, the prints it leaves in the snow, the ornament and the flap. `check.py` then checks the bake with numbers: the eye keeps clear of walls, posts, rail, door, steps, snow and the things in the yard, every footfall is on its surface, the paw really touches the ornament, speeds and stride rates are a cat's, the leap is a free fall.
3. **Picture**: Blender's Cycles path tracer renders each frame from that eye with a 100° fisheye lens, depth of field and motion blur. The lights are the light: the bulbs colour the snow and turn into discs when out of focus. Prints appear in the snow as the paws make them. Output is linear EXR.
4. **Finish**: `post.py` averages out render noise along the known camera path, then adds the falling snow (in world space, lit by the bulbs, the street lamp and the headlights, hidden by what is in front of it, kept out from under roofs), the powder the cat throws up, its breath, halation round the lights, eyelids, tone curve and grain.
5. **Sound**: `audio.py` synthesises the whole track from the same baked performance: paws in powder and on wood, the purr, the flap's clack, the ornament's glass, the car and the dog, the hush of snowfall, and *Silent Night* (Gruber, 1818) from a radio indoors.

## Rebuild

`./make.sh` runs every step in order and writes `cat_view.mp4`. It needs Blender 5.1, ffmpeg and Python 3.13 with NumPy, SciPy, Numba, OpenCV, OpenEXR and scikit-image. Set `PY` to that Python if it is not the default `python3`, and `BLENDER` to Blender's path if it is not on the `PATH`. It renders with Metal on a Mac, and with OptiX or else CUDA on an NVIDIA GPU; `CYCLES_DEVICE=CUDA` forces one of them.

```bash
pip install numpy scipy numba opencv-python-headless OpenEXR scikit-image
BLENDER=/path/to/blender-5.1.2-linux-x64/blender ./make.sh      # local NVIDIA GPU: OptiX, or CUDA with CYCLES_DEVICE=CUDA in front
```

The steps of `make.sh`: 1 plants and frost, 2 the forelimb, the lights and the ornaments in the bed, 3 the bake and its check, 4 tone curve and the map of what is under a roof, 5 the picture, 6 finishing, sound and the film. `./make.sh 6` starts at step 6 and leaves the earlier ones alone. Steps 1 to 4 take a few minutes and need no GPU.

The picture is the long step. How long is not known yet: the squirrel film took about 16 seconds a frame on an M3 Pro and 8 on a Colab L4, and this one, lit by thousands of small bulbs, is given more samples (32 to 64 a pixel, see `plan()` in `render.py`). It can be stopped and started again: finished frames are kept in `build/`. Delete that folder to start from nothing.

`FILM_SCALE=2 ./make.sh 5` renders the same film in 3840 × 2160 to `cat_view_2x.mp4`, next to the 1080p one. It has four times the pixels, so it takes about four times as long. Blur, glare, snow and grain are given in 1080p pixels and grow with the picture, so the look stays the same.

### Vertical, for Shorts and Reels

`FILM_ASPECT=vertical ./make.sh 5` renders a 1080 × 1920 film to `cat_view_vertical.mp4` (H.264, yuv420p, AAC, 30 fps, faststart), with its own frames in `build/exr_vertical` and `build/frames_vertical`, beside the wide one. It combines with `FILM_SCALE` and `FILM_QUALITY`, and the Colab scripts take the same variables.

It is a framing of its own, not a crop. The wide film looks through a 21 mm equisolid fisheye: 101° across, 56° up and down. The vertical one uses 17 mm on the tall frame: 69° across and 128° up and down, so it shows more of the ground before the paws and of the lights overhead than the wide film does, and less to the sides. The performance is the same; what the cat looks at is in the middle of both. The vertical camera's axis is lowered by 5°, which puts that middle in the part of the screen the apps leave free (they cover about the top tenth, the bottom fifth and a strip on the right). `check.py` measures, for both formats, that the flap, the landing place, the ornament, the patting paw, the headlights, the front door and the hoard are in the picture when the story needs them, and in the free part of the vertical one. All of this is in `src/frame.py`.

In the vertical film the forelimbs show far more (in the leap they fill the lower half), and the ornament carried in the mouth is a large red ball at the bottom of the frame on the way home.

### Quicker renders

| `FILM_QUALITY` | picture | samples a pixel | film | a frame on an L4 or an RTX 3070 Laptop (estimates, not measured) |
|---|---|---|---|---|
| `draft` | 960 × 540 (540 × 960 vertical) | 8 | `cat_view_draft.mp4` | 1 to 3 s: the whole film in well under an hour |
| `preview` | full size | half the plan, 16 to 32 | `cat_view_preview.mp4` | 6 to 15 s |
| `final` (default) | full size | the plan in `render.py`, 32 to 64 | `cat_view.mp4` | 10 to 25 s: 3 to 6 hours |

`FILM_SPP=24` sets the samples of every frame, whatever the preset. Each preset has its own frames in `build/`, so a draft does not disturb a final render. The estimates start from the squirrel film (8 s a frame on an L4 at 26 to 56 samples) and allow for more samples and harder light; the only measurement made is on four CPU cores without a GPU: a draft frame took 34 to 40 s.

What is done for speed and memory: the denoiser (OpenImageDenoise, on the GPU) and the clean-up along the camera path in `post.py` make low sample counts usable; Cycles' light tree is on, because the set is lit by 3,200 small bulbs; the neighbours' bulbs are seen but not sampled as lamps; the indirect light is clamped; repeated geometry (fir needles, distant trees) is instanced. Adaptive sampling and the OptiX denoiser are not used: neither could be tried here.

Memory: rendering a draft frame on the CPU, the whole Blender process peaked at 3.8 GB. That is not a measurement of GPU memory, but it suggests the scene fits in 8 GB at 1080p. 4K has not been tried.

The frames can be shared out, on one machine after another or on several: `render.py` takes a first and a last frame and skips what exists.

```bash
cd src
blender -b -P render.py -- ../build/exr 0 449 0 0        # one machine; run again while it ends with status 3
blender -b -P render.py -- ../build/exr 450 899 0 0      # another (the folder is build/exr_vertical, build/exr_draft ... with the variables set)
```

On Colab the same is `bash /content/cat/colab/render.sh 0 449`. Two Blender processes on one 8 GB GPU would each need the whole scene in memory, so that is not advised.

`render.py` renders at most 50 frames per Blender process and checks every frame for black holes (in long runs of the squirrel film, Cycles sometimes drew the limbs as black shapes). If it finds one, it throws that run away and `make.sh` starts it again.

For a look before the long render, `FILM_THUMB=320` makes Blender and `post.py` work at 320 × 180 on chosen frames:

```bash
cd src; FILM_THUMB=320 blender -b -P render.py -- ../build/exr_thumb 100,200,330,560,660,740,860 0 0 0 && FILM_THUMB=320 python3 post.py ../build/exr_thumb ../build/frames_thumb 0 899 1 2
```

(`post.py` ends with status 1 and a list of the frames it did not find; the ones it found are finished.) `CYCLES_DEVICE=CPU` lets such test frames render without a GPU.

The brightness of the lights against the dusk, the amount of falling snow and the strength of the glow can only be judged in rendered frames. The numbers to turn are at the top of `post.py`, in `light()` in `stage.py`, in `lights.py` (bulb strengths) and the `ev` keys in `film.py`.

### On Google Colab

On a machine without a GPU, the picture can be rendered on Colab. With the [`colab` CLI](https://pypi.org/project/google-colab-cli/) signed in, and steps 1 to 4 of `make.sh` done here:

```bash
colab new -s film --gpu L4
colab/push.sh film                                                        # code, geometry, lights, the bake, tone curve, skymap
colab ssh -s film -- bash /content/cat/colab/setup.sh                     # Blender 5.1.2 and the Python packages
colab ssh -s film -- 'mkdir -p /content/cat/build/log; nohup setsid bash /content/cat/colab/render.sh > /content/cat/build/log/render.log 2>&1 < /dev/null &'
colab/pull.sh film                                                        # brings frames to build/exr until the render has ended
colab stop -s film
```

For 4K, put `FILM_SCALE=2` in front of `bash /content/cat/colab/render.sh` (as `env FILM_SCALE=2`) and of `colab/pull.sh`. Then `./make.sh 6` (for 4K: `FILM_SCALE=2 ./make.sh 6`) turns the frames into the film.

`render.sh` skips finished frames, so after a lost session the same commands go on where it stopped, once `build/exr` has been copied to the new one. A Colab runtime accepts only one SSH connection at a time: close `pull.sh` before opening another.

## License

This project is licensed under the [MIT License](LICENSE).
