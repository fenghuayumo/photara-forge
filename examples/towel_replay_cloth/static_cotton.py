"""Reuse stationary cotton instances for the checked robot_pick_cotton_bound animation.

The intervals below are specific to this recording: every evaluated cloth vertex
was stationary through 3071. A 70 mm conservative pad-distance test retained
all frames with a non-negligible change in the selected cotton loft profile.
Recheck the intervals if the cloth or the robot animation is edited.
"""
import bpy
import numpy as np

FIRST_DEFORMATION = 3072
APPROACHES = ((1359, 1372), (1499, 1541), (1554, 1597),
              (1812, 1947), (2032, 2238), (2775, 2885))


def named(group, name):
    node = group.nodes.new('GeometryNodeInputNamedAttribute')
    node.data_type = 'FLOAT_VECTOR'
    node.inputs['Name'].default_value = name
    return node.outputs['Attribute']


def by_type(group, kind):
    return next(n for n in group.nodes if n.type == kind)


def capture_rest(scene, carrier):
    modifier = carrier.modifiers[0]
    live = modifier.node_group
    probe = live.copy()
    ins = by_type(probe, 'INSTANCE_ON_POINTS')
    geo = ins.inputs['Points'].links[0].from_socket
    for name, socket in [('fixed_rotation', 'Rotation'), ('fixed_scale', 'Scale')]:
        store = probe.nodes.new('GeometryNodeStoreNamedAttribute')
        store.data_type = 'FLOAT_VECTOR'
        store.inputs['Name'].default_value = name
        probe.links.new(geo, store.inputs['Geometry'])
        probe.links.new(ins.inputs[socket].links[0].from_socket, store.inputs['Value'])
        geo = store.outputs[0]
    probe.links.new(geo, by_type(probe, 'GROUP_OUTPUT').inputs[0])
    try:
        modifier.node_group = probe
        scene.frame_set(1)
        dg = bpy.context.evaluated_depsgraph_get()
        evaluated = carrier.evaluated_get(dg).data
        result = {}
        for name in ('fixed_rotation', 'fixed_scale', 'position'):
            values = np.empty(len(evaluated.vertices)*3, 'f')
            evaluated.attributes[name].data.foreach_get('vector', values)
            result[name] = values
    finally:
        modifier.node_group = live
        bpy.data.node_groups.remove(probe)
    return result


def prune(group):
    used = set()
    def visit(node):
        if node in used:
            return
        used.add(node)
        for socket in node.inputs:
            for link in socket.links:
                visit(link.from_node)
    visit(by_type(group, 'GROUP_OUTPUT'))
    for node in list(group.nodes):
        if node not in used:
            group.nodes.remove(node)


def install(scene):
    live = scene.objects['毛巾 | 随布面变形的棉圈']
    frame = scene.frame_current
    if live.data.attributes.get('fixed_rotation'):
        raise ValueError('Static cotton already installed')
    result = capture_rest(scene, live)
    live.data.vertices.foreach_set('co', result.pop('position'))
    for name,values in result.items():
        attr = live.data.attributes.new(name, 'FLOAT_VECTOR', 'POINT')
        attr.data.foreach_set('vector', values)
    live.data.update()
    variants = {'live': live}
    for mode, label in [('rest','静止毛圈'), ('near','静止布面近爪压缩')]:
        obj = live.copy()
        obj.name = '毛巾 | '+label
        live.users_collection[0].objects.link(obj)
        group = live.modifiers[0].node_group.copy()
        group.name = label
        obj.modifiers[0].node_group = group
        ins = by_type(group, 'INSTANCE_ON_POINTS')
        group.links.new(by_type(group, 'GROUP_INPUT').outputs[0], ins.inputs['Points'])
        group.links.new(named(group,'fixed_rotation'), ins.inputs['Rotation'])
        if mode == 'rest':
            group.links.new(named(group,'fixed_scale'), ins.inputs['Scale'])
        else:
            normals = next(n for n in group.nodes if n.type == 'STORE_NAMED_ATTRIBUTE'
                           and n.inputs['Name'].default_value == 'cotton_normal')
            surface = normals.inputs['Geometry'].links[0].from_socket
            for link in list(normals.outputs[0].links):
                group.links.new(surface,link.to_socket)
        prune(group)
        variants[mode] = obj
    events = {1:'rest',FIRST_DEFORMATION:'live'}
    for first,last in APPROACHES:
        events[first] = 'near'
        events[last+1] = 'rest'
    for mode,obj in variants.items():
        last_value = None
        for f,active in sorted(events.items()):
            hidden = mode != active
            if hidden != last_value:
                for prop in ('hide_viewport','hide_render'):
                    setattr(obj,prop,hidden)
                    obj.keyframe_insert(data_path=prop,frame=f)
                last_value = hidden
    scene.frame_set(frame)
