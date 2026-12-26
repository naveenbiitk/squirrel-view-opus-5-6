"""Captions of Retriever View: a short fall saying for each shot.

The list needs nothing but Python. Run inside Blender to draw each caption once as
a transparent picture the size of the film (ffmpeg lays them over the frames):
    blender -b --factory-startup -P src/retriever_captions.py -- OUTDIR WIDTH HEIGHT
"""
import sys

# start, end (seconds; inside the shot they belong to), text. Lines break at "\n".
CAPTIONS = [
    (.45, 3.45, "Sweater weather.\nFur edition."),
    (4.05, 8.25, "Crunch, crunch, crunch:\nthe sound of October."),
    (8.95, 12.25, "Pumpkin spice?\nSmells nice."),
    (12.85, 14.75, "Wait. Is that... a ball?"),
    (15.25, 17.25, "Fall in love\nwith the little things."),
    (17.85, 22.55, "Autumn leaves.\nSo do I, with the ball."),
    (23.15, 25.45, "Home is where the porch is."),
    (26.05, 29.55, "Happy fall, y'all."),
]
FADE = .32                       # seconds of fade in and out
# Shorts and Reels cover about the top tenth, the bottom fifth and a strip on the right:
# the captions sit just above the bottom fifth, a little left of centre in the tall film.
PLACE = {'vertical': (.47, .255), 'landscape': (.5, .115)}   # centre x, baseline of the block, as shares of the frame
WIDTH = {'vertical': .78, 'landscape': .56}                  # widest a caption may be, as a share of the frame's width


def srt():
    """The same captions as a subtitle file."""
    def stamp(t):
        ms = round(t*1000)
        return '%02d:%02d:%02d,%03d' % (ms//3600000, ms//60000 % 60, ms//1000 % 60, ms % 1000)
    return ''.join(f'{i}\n{stamp(a)} --> {stamp(b)}\n{text}\n\n' for i, (a, b, text) in enumerate(CAPTIONS, 1))


def ffmpeg_filter(first=1):
    """The ffmpeg filter graph that fades each caption picture (inputs first, first+1, ...) in and out over the film (input 0)."""
    g = ['[0:v]format=gbrp[v0]']
    for k, (a, b, _) in enumerate(CAPTIONS):
        g.append(f'[{first+k}:v]format=rgba,fade=t=in:st={a:.3f}:d={FADE}:alpha=1,fade=t=out:st={b-FADE:.3f}:d={FADE}:alpha=1[c{k}]')
        g.append(f"[v{k}][c{k}]overlay=format=auto:enable='between(t,{a:.3f},{b:.3f})'[v{k+1}]")
    return ';'.join(g), f'[v{len(CAPTIONS)}]'


def draw(folder, width, height):
    import bpy
    layout = 'vertical' if height > width else 'landscape'
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    sc = bpy.context.scene
    r = sc.render
    r.engine = 'CYCLES'
    sc.cycles.device = 'CPU'
    sc.cycles.samples = 16
    sc.cycles.use_denoising = False
    r.film_transparent = True
    r.resolution_x, r.resolution_y, r.resolution_percentage = width, height, 100
    r.image_settings.file_format = 'PNG'
    r.image_settings.color_mode = 'RGBA'
    sc.view_settings.view_transform = 'Standard'
    cam = bpy.data.cameras.new('caption camera')
    cam.type = 'ORTHO'
    cam.sensor_fit = 'HORIZONTAL'
    cam.ortho_scale = 1.                               # the frame is 1 unit wide
    sc.camera = bpy.data.objects.new('caption camera', cam)
    sc.collection.objects.link(sc.camera)
    sc.camera.location = (0, 0, 10)

    def flat(name, colour, alpha):
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        nt = m.node_tree
        nt.nodes.clear()
        out = nt.nodes.new('ShaderNodeOutputMaterial')
        mix = nt.nodes.new('ShaderNodeMixShader')
        mix.inputs[0].default_value = alpha
        e = nt.nodes.new('ShaderNodeEmission')
        e.inputs['Color'].default_value = (*colour, 1)
        nt.links.new(nt.nodes.new('ShaderNodeBsdfTransparent').outputs[0], mix.inputs[1])
        nt.links.new(e.outputs[0], mix.inputs[2])
        nt.links.new(mix.outputs[0], out.inputs[0])
        return m
    cream, shade = flat('caption cream', (1., .93, .80), 1.), flat('caption shade', (.05, .025, .01), .82)
    aspect = height/width
    cx, base = PLACE[layout]
    for k, (_, _, text) in enumerate(CAPTIONS):
        made = []
        for mat, dz, grow in ((shade, 0., .0022), (cream, .1, 0.)):
            d = bpy.data.curves.new('caption', 'FONT')   # Blender's own built-in font
            d.body = text
            d.align_x, d.align_y = 'CENTER', 'BOTTOM'
            d.size = .068 if layout == 'vertical' else .040
            d.space_line = 1.12
            d.offset = grow                              # the shade is a little fatter: a soft edge on any background
            d.materials.append(mat)
            o = bpy.data.objects.new('caption', d)
            sc.collection.objects.link(o)
            o.location = (cx-.5, (base-.5)*aspect - (.0035 if grow else 0), dz)
            made.append(o)
        bpy.context.view_layer.update()
        wide = max(o.dimensions.x for o in made)
        if wide > WIDTH[layout]:                         # a long line is set smaller rather than run off the frame
            for o in made:
                o.scale = (WIDTH[layout]/wide,)*3
        r.filepath = f'{folder}/caption_{k}.png'
        bpy.ops.render.render(write_still=True)
        for o in made:
            bpy.data.objects.remove(o, do_unlink=True)
    with open(f'{folder}/captions.srt', 'w', encoding='utf-8') as f:
        f.write(srt())


if __name__ == '__main__':
    if '--' in sys.argv:
        a = sys.argv[sys.argv.index('--')+1:]
        draw(a[0], int(a[1]), int(a[2]))
    else:                                                # plain Python: the filter graph and the label of its result, for make_retriever.sh
        print(*ffmpeg_filter(int(sys.argv[1]) if len(sys.argv) > 1 else 1), sep='\n')
