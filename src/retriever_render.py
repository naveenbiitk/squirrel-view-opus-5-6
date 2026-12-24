"""Prepare a saved Retriever scene. Only the shell's explicit -a starts a render."""
import os
from pathlib import Path

BACKENDS = ('OPTIX', 'METAL', 'CUDA', 'HIP', 'ONEAPI')


def select_device(cycles, prefs, requested):
    """Make an explicit request strict. AUTO uses the first available GPU family."""
    requested = requested.upper()
    if requested == 'CPU':
        cycles.device = 'CPU'
        return 'CPU'
    kind, _, extra = requested.partition('+')
    if requested != 'AUTO' and (kind not in BACKENDS or requested not in (kind,kind+'+CPU')):
        raise ValueError(f'Unknown RENDER_DEVICE={requested!r}')
    for backend in BACKENDS if requested == 'AUTO' else [kind]:
        try:
            prefs.compute_device_type = backend
        except (TypeError, ValueError):
            continue  # This Blender build omits the backend.
        devices = prefs.get_devices_for_type(backend)
        names = [d.name for d in devices if d.type == backend]
        if names:
            for d in devices:
                d.use = d.type == backend or (extra == 'CPU' and d.type == 'CPU')
            cycles.device = 'GPU'
            return backend + ' ' + ', '.join(names) + (' + CPU' if extra else '')
    if requested != 'AUTO':
        raise RuntimeError(f'No device available for {requested}. Use AUTO or CPU.')
    cycles.device = 'CPU'
    return 'CPU (no supported GPU detected)'


def complete(path, width, height):
    """Check PNG header, dimensions and final IEND chunk after an interruption."""
    with path.open('rb') as stream:
        header = stream.read(24)
        if (len(header) != 24 or header[:8] != b'\x89PNG\r\n\x1a\n'
                or header[12:16] != b'IHDR'
                or int.from_bytes(header[16:20], 'big') != width
                or int.from_bytes(header[20:24], 'big') != height):
            return False
        stream.seek(-12, 2)
        return stream.read() == bytes.fromhex('00000000 49454e44 ae426082')


def prepare_frames(directory, frames, width, height):
    count = 0
    for frame in frames:
        path = directory / f'f{frame:04d}.png'
        if path.is_file():
            if complete(path, width, height):
                count += 1
            else:
                # Keep the interrupted file for inspection outside Blender's sequence.
                path.replace(path.with_suffix('.png.partial'))
    return count


def prepare():
    import bpy
    sc = bpy.context.scene
    r = sc.render
    layout, quality = sc.get('retriever_format'), sc.get('retriever_quality')
    if layout not in ('vertical','landscape') or quality not in ('preview','social','cinematic'):
        raise ValueError('Rebuild with ./make_retriever.sh build before rendering')
    for name, saved in (('FORMAT',layout), ('QUALITY',quality)):
        if os.getenv(name, saved) != saved:
            raise ValueError(f'{name} differs from the saved build. Run the build again.')
    if (r.resolution_y > r.resolution_x) != (layout == 'vertical'):
        raise ValueError('Saved format and output resolution disagree')
    device = select_device(sc.cycles, bpy.context.preferences.addons['cycles'].preferences,
                           os.getenv('RENDER_DEVICE', 'AUTO'))
    print('Cycles device:', device, flush=True)
    # Check the caps again after reopening the .blend, including shot boundaries.
    caps = []
    for marker in sorted(sc.timeline_markers, key=lambda m:m.frame):
        sc.frame_set(marker.frame)
        caps.append(sc.cycles.samples)
    sc.frame_set(sc.frame_start)
    if list(sc['retriever_caps']) != caps:
        raise RuntimeError(f'Saved shot samples changed on reload: {caps}')
    print(layout, quality, f'{r.resolution_x}x{r.resolution_y}', 'shot caps', caps,
          'persistent data', r.use_persistent_data, flush=True)
    folder = os.environ.get('RETRIEVER_FRAMES')
    if not folder:
        return
    directory = Path(folder)
    directory.mkdir(parents=True, exist_ok=True)
    frames = range(sc.frame_start,sc.frame_end+1)
    count = prepare_frames(directory,frames,r.resolution_x,r.resolution_y)
    r.filepath = str(directory / 'f####')
    r.use_overwrite = False
    r.use_placeholder = False
    print(f'Reusing {count}/{len(frames)} completed frames.', flush=True)
    (directory / 'profile.txt').write_text(f'{layout} {quality}\n', encoding='ascii')


if __name__ == '__main__':
    prepare()
