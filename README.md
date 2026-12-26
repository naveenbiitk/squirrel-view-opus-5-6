# Squirrel View

`squirrel_view.mp4` is a 30-second, 1920 × 1080, 30 fps film: an oak wood seen through the eyes of a red squirrel.

Everything in it is made by the code in `src/`. There are no photos, scans, downloaded models, stock sounds or generative video/image models.

## What happens

| Time | |
|---|---|
| 0.0 | Eyelids open inside a tree hollow, a sniff, paws on the rim, out through the hole |
| 3.6 | Run along a mossy limb to its tip |
| 8.0 | Look down, judge the distance, crouch |
| 9.6 | The leap, in slow motion, and the landing |
| 12.8 | Down a trunk, across the forest floor, over a log |
| 17.3 | An acorn: sniffed, picked up and turned in the paws |
| 21.3 | A hawk's shadow, a look up, and the sprint home |
| 26.0 | Up the oak, into the hollow, the acorn joins the hoard |
| 28.2 | One last look out, and the eyes close |

## How it is made

1. **Assets**: Python/NumPy scripts write the oak bark, leaves with veins, trees, moss, ferns, mushrooms, acorns, litter and the furred paws as meshes, hair curves and textures.
2. **Performance**: `film.py` bakes the squirrel's 30 seconds: eye path, gaze, focus, pupil, eyelids, footfalls and the acorn.
3. **Picture**: Blender's Cycles path tracer renders each frame from that eye with a 100° fisheye lens, depth of field, motion blur and a physical sky. Output is linear EXR.
4. **Finish**: `post.py` averages out render noise along the known camera path, then adds the light shafts, dust in the air, glare, eyelids, tone curve and grain.
5. **Sound**: `audio.py` synthesises the whole track from the same baked performance, so every footfall lands on its frame.

## Rebuild

`./make.sh` runs every step in order and overwrites `squirrel_view.mp4`. It needs Blender 5.1, ffmpeg and Python 3.13 with NumPy, SciPy, Numba, OpenCV, OpenEXR and scikit-image. Set `PY` to that Python if it is not the default `python3`, and `BLENDER` to Blender's path if it is not on the `PATH`. It renders with Metal on a Mac, and with OptiX or else CUDA on an NVIDIA GPU; `CYCLES_DEVICE=CUDA` forces one of them.

The picture takes about 16 seconds a frame on an M3 Pro, roughly 4 hours in all. It can be stopped and started again: finished frames are kept in `build/`. Delete that folder to start from nothing. `./make.sh 6` starts at step 6 of the script, the finishing, and leaves the earlier ones alone.

`FILM_SCALE=2 ./make.sh 5` renders the same film in 3840 × 2160 to `squirrel_view_2x.mp4`, next to the 1080p one. It has four times the pixels, so it takes about four times as long. Blur, glare, dust and grain are given in 1080p pixels and grow with the picture, so the look stays the same.

In long runs on this Mac, Cycles sometimes drew the squirrel's limbs as black shapes. I did not find the cause; the GPU running short of memory is my best guess. So `render.py` renders at most 50 frames per Blender process and checks every frame for black holes. If it finds one, it throws that run away and `make.sh` starts it again.

In a rebuild the acorns and the straw in the hollow lie a little differently, because this film's pile was made before my last changes to the hollow and the acorn.

### On Google Colab

blender.org has no Linux build of Blender 5.1 for ARM, so on an ARM machine, or without a GPU, the picture can be rendered on Colab. On an L4 (OptiX) a frame takes about 8 seconds, half the time of the M3 Pro. With the [`colab` CLI](https://pypi.org/project/google-colab-cli/) signed in, and steps 1 to 4 of `make.sh` done here except for `sunmap.py`:

```bash
colab new -s film --gpu L4
colab/push.sh film                                                        # code, textures, geometry, track, tone curve
colab ssh -s film -- bash /content/squirrel/colab/setup.sh                # Blender 5.1.2 and the Python packages
colab ssh -s film -- 'mkdir -p /content/squirrel/build/log; nohup setsid bash /content/squirrel/colab/render.sh > /content/squirrel/build/log/render.log 2>&1 < /dev/null &'
colab/pull.sh film                                                        # brings frames to build/exr until the render has ended
colab stop -s film
```

For 4K, put `FILM_SCALE=2` in front of `bash /content/squirrel/colab/render.sh` (as `env FILM_SCALE=2`) and of `colab/pull.sh`. Then `./make.sh 6` turns the frames into the film.

`render.sh` skips finished frames, so after a lost session the same commands go on where it stopped, once `build/exr` has been copied to the new one. A Colab runtime accepts only one SSH connection at a time: close `pull.sh` before opening another.

Only source code is included. Run the build locally to generate the assets, frames, audio and final video.

## License

This project is licensed under the [MIT License](LICENSE).

## Retriever View — autumn suburban edition

A 30-second, 30 fps companion film. The default is 1080 × 1920 for Shorts and Reels. It replaces the
squirrel's tree-climbing adventure with a domestic golden retriever discovering
a pumpkin patch and retrieving a tennis ball in a warm, early-autumn American
front yard. The existing squirrel film and rebuild scripts remain intact.

**Art direction.** An ivory clapboard house, graphite gabled roof, sage front
door with wreath, porch railings and pumpkins, neighboring houses, picket
fence, driveway and concrete walk, individual grass blades and red/gold maple
leaves. Warm low-angle afternoon sunlight, a physical sky, a real scale set.
The retriever has a broad skull, floppy feathered ears, black nose, four
articulated legs and rounded four-toed paws, a swinging plume tail, and tapered
golden/cream coat fibers. The low eye-level camera sits just ahead of the brow so that
muzzle and paw motion belong to the same animal as the exterior shots.

| Time | Story / shot |
|---|---|
| 0–3.7 s | Low exterior establishing shot: dog in the yard, turns toward pumpkin patch |
| 3.7–8.6 s | Eye-level trot alongside the walk |
| 8.6–12.6 s | Close, restrained sniff at a ribbed pumpkin |
| 12.6–15 s | POV turns toward a rolling tennis ball |
| 15–17.5 s | Ground-level pickup close-up; ball passes from lawn to mouth |
| 17.5–22.9 s | Exterior tracking shot of the retrieval |
| 22.9–25.7 s | Canine eye-level homeward movement |
| 25.7–30 s | A quiet homecoming exterior with the ball and a wagging tail |

### Build and check without rendering

Use Blender 5.1 with its bundled NumPy. Set `BLENDER` to the executable
path if it is outside your PATH. From the repository root, run

```bash
./make_retriever.sh build
./make_retriever.sh check
```

The default is **vertical social**. Build saves one scene at
`build_retriever/retriever.blend`. Check reopens it and reports dimensions,
device choice, per-shot sample caps and persistent data. Neither step renders
images. The build evaluates all 900 frames, checking foot placement, camera
cuts, grip continuity and the projected positions of the main subjects.
Portrait uses eight separately framed cameras. The close-up checks reserve
space beside and below the nose and ball for interface overlays.

The dog bounces at every step; the picture must not. The cameras are solved
after the performance, one whole shot at a time, along the smoothest path that
still follows the dog. The POV shots keep 15 percent of the head's bounce.
The build follows fixed points of the lawn and the houses through each shot
and prints how far they jump, in pixels at 1080p. It stops if the bounce above
about 2 Hz passes 0.5 px in an exterior shot or 1.8 px in a POV shot, if a
camera or its focus jerks, if a tilt passes 26 px per frame, or if a POV lens
comes within 26 mm of the dog's skin.

### Choose a target at build time

| QUALITY | Vertical frame | Motion / detail cap | Minimum samples | Noise threshold | Max bounces | PNG |
|---|---|---|---|---|---|---|
| preview | 540 × 960 | 16 / 16 | 4 | 0.060 | 3 | 8-bit |
| social (default) | 1080 × 1920 | 64 / 128 | 8 | 0.018 | 6 | 8-bit |
| cinematic | 1080 × 1920 | 256 / 256 | 32 | 0.008 | 10 | 16-bit |

All profiles use adaptive sampling and denoising. Social raises the cap for
the pumpkin, pickup and homecoming close-ups. Preview disables motion blur
and depth of field to check timing quickly. Fine hair and shadow detail can
look noisier at lower settings. Actual render time depends on the device
and how quickly each region reaches the noise threshold.

Choose **one** of these builds. Each replaces the current saved scene.

```bash
QUALITY=preview ./make_retriever.sh build
FORMAT=vertical QUALITY=social ./make_retriever.sh build
FORMAT=landscape QUALITY=cinematic ./make_retriever.sh build
```

- `FORMAT=landscape` restores the original 16:9 camera compositions and swaps
  the frame dimensions in the table.
- `FILM_SCALE=2` doubles both dimensions. Social and cinematic then produce
  2160 × 3840 in portrait or 3840 × 2160 in landscape.
- `RETRIEVER_SAMPLES=48` sets one cap across all shots. The adaptive minimum
  is clamped to this cap.
- `RETRIEVER_PERSISTENT=0` disables scene data reuse between frames if
  memory is tight. This setting defaults to 1.

### Render or resume

After building, use the same saved scene for rendering. This step also
requires Python 3 and ffmpeg with libx264.

```bash
./make_retriever.sh render
```

The launcher tries OptiX, Metal, CUDA, HIP and oneAPI in order, then CPU.
Use `RENDER_DEVICE=METAL ./make_retriever.sh check` to test a particular
backend and set the same variable on the render command. An unavailable
explicit backend stops with an error. `RENDER_DEVICE=CPU` bypasses GPU
detection. The launcher changes settings only for that Blender process.

To continue after interruption, repeat **render** without rebuilding. Each
saved scene has its own frame directory keyed by its file hash. The launcher
checks PNG dimensions and the end marker, moves interrupted files to
`.png.partial` and lets Blender skip the completed frames. A rebuild can
change the hash. Avoid simultaneous renders of the same scene.

The film gets quiet background music and a caption in each shot: a short fall
saying about what the dog is up to ("Pumpkin spice? Smells nice."). The music is
an original fingerpicked tune computed by `src/retriever_audio.py` (plucked
strings, a whistle, a pad; no samples and no existing song), mixed low (peak
0.22 of full scale; change `LEVEL` there). The captions are listed in
`src/retriever_captions.py` with their times; Blender draws each once in its
built-in font and ffmpeg fades them over the frames, above the part of the
screen that Shorts and Reels cover. The same text is written next to the film
as `.srt`. `MUSIC=0` and `CAPTIONS=0` on the render command leave either out;
a finished render can be re-encoded with different captions or music by
repeating **render**, which reuses the frames.

The H.264 output uses 30 fps and 8-bit 4:2:0, with AAC sound. Vertical writes
`retriever_view_vertical.mp4` and landscape writes `retriever_view.mp4`.
Preview adds `_preview` before the extension. Social and cinematic share an
output filename for each orientation, so save a copy to keep both versions.

### Tests

```bash
python3 -m unittest discover -s src -p 'test_retriever*.py' -v
```

These tests run without Blender on Python 3.11+. The branch workflow also
builds and reopens scenes on Linux using the official Blender releases
4.3.2 and 5.1.2. It never starts a frame render.

### Where to edit

- `src/retriever_settings.py` holds the profiles and sample schedule.
- `src/retriever_render.py` chooses a device and checks existing frames.
- `src/retriever_motion.py` defines the route, stance and swing, ground
  heights, ball roll and pickup geometry, and both bows: how far the trunk
  leans about the hips (`SNIFF_LEAN`, `PICK_LEAN`) and when the trunk, neck
  and head each move (`beats`). Keep ground heights in sync with
  the dimensions of the walk and garden in `src/retriever_assets.py`.
- `src/retriever_dog.py` constructs the body from connected cross sections,
  samples hair roots by surface area and adds eyelids, paws, collar and tag.
- `src/retriever_camera.py` holds the cuts, lenses and blocking of the eight
  cameras, how closely they follow the dog, and the limits on their motion.
- `src/retriever.py` solves the leg joints, bakes the acting, configures
  Cycles and validates the resulting scene.
- `src/retriever_assets.py` builds the house, patch, trees and turf.

For visual review later, inspect frames 305 (nose and rind), 508 (grip),
620 (return stride) and 851 (eyes and coat). The build checks cannot judge
fur shading, occlusion or whether the motion reads naturally.
