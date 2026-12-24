"""The air of a snowy dusk: aerial perspective built into every material (exact under blur). Distance fades into the blue-grey of falling snow."""
from bl import *
def haze(beta=.011, base=(.105, .150, .215)):
    """Single scattering along the camera ray: extinction, and the cold light of the sky scattered in. Light sources (materials named lit_...) fade the same way but go on lighting the set."""
    g = bpy.data.node_groups.new('haze', 'ShaderNodeTree'); g.interface.new_socket('Shader', in_out='INPUT', socket_type='NodeSocketShader'); g.interface.new_socket('Shader', in_out='OUTPUT', socket_type='NodeSocketShader')
    t = NT(g, False); gi, go = t.n('NodeGroupInput'), t.n('NodeGroupOutput'); lp = t.n('ShaderNodeLightPath').outputs; f = t.m('MULTIPLY', lp['Is Camera Ray'], t.m('SUBTRACT', 1., t.m('EXPONENT', t.m('MULTIPLY', t.m('MAXIMUM', t.m('SUBTRACT', lp['Ray Length'], 2.), 0.), -beta))))
    up = t.m('MULTIPLY_ADD', t.n('ShaderNodeSeparateXYZ', {0: t.n('ShaderNodeNewGeometry').outputs['Incoming']}).outputs[2], -.30, 1.); t.put(go.inputs[0], t.n('ShaderNodeMixShader', {0: f, 1: gi.outputs[0], 2: t.n('ShaderNodeEmission', {'Color': (*base, 1), 'Strength': up})}))
    for m in bpy.data.materials:
        if not m.node_tree: continue
        for o in [n for n in m.node_tree.nodes if n.bl_idname == 'ShaderNodeOutputMaterial']:
            l = o.inputs[0].links
            if not l: continue
            s = l[0].from_socket; q = m.node_tree.nodes.new('ShaderNodeGroup'); q.node_tree = g; m.node_tree.links.new(s, q.inputs[0]); m.node_tree.links.new(q.outputs[0], o.inputs[0])
        if not m.name.startswith('lit_') or m.name == 'lit_far': m.cycles.emission_sampling = 'NONE'      # the neighbours' bulbs are seen, as discs of light, but nothing is gained by sampling them as lamps
