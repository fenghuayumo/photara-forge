"""Executed by Blender only. Apply an allowlisted appearance state and render."""
import hashlib
import json
import math
from pathlib import Path
import sys

import bpy


def fingerprint(scene):
    """Hash evaluated geometry and non-light transforms, plus the active camera."""
    digest = hashlib.sha256()
    graph = bpy.context.evaluated_depsgraph_get()
    for obj in sorted(scene.objects, key=lambda o: o.name):
        if obj.type == 'LIGHT':
            continue
        digest.update(repr((obj.name, obj.type, list(map(tuple, obj.matrix_world)),
                            obj.hide_render)).encode())
        if obj.type in {'MESH', 'CURVE', 'SURFACE', 'META', 'FONT'}:
            evaluated = obj.evaluated_get(graph)
            mesh = evaluated.to_mesh()
            try:
                digest.update(repr(([tuple(v.co) for v in mesh.vertices],
                                    [tuple(p.vertices) for p in mesh.polygons])).encode())
            finally:
                evaluated.to_mesh_clear()
    camera = scene.camera
    digest.update(repr((camera.name, camera.data.type, camera.data.lens,
                        camera.data.sensor_width, camera.data.sensor_height,
                        camera.data.sensor_fit, camera.data.shift_x, camera.data.shift_y,
                        camera.data.ortho_scale, camera.data.clip_start, camera.data.clip_end,
                        scene.render.resolution_x, scene.render.resolution_y,
                        scene.render.resolution_percentage, scene.render.pixel_aspect_x,
                        scene.render.pixel_aspect_y, scene.view_settings.view_transform,
                        scene.view_settings.look, scene.view_settings.gamma,
                        camera.data.dof.use_dof)).encode())
    return digest.hexdigest()


def apply(action):
    kind, prop, value = action['kind'], action['property'], action['value']
    if kind == 'material':
        if prop not in {'Base Color', 'Roughness', 'Metallic', 'Specular IOR Level'}:
            raise ValueError('unsupported material property')
        mat = bpy.data.materials[action['name']]
        principled = [n for n in mat.node_tree.nodes if n.type == 'BSDF_PRINCIPLED']
        if len(principled) != 1:
            raise ValueError('material must have one Principled BSDF')
        socket = principled[0].inputs[prop]
        if socket.is_linked:
            raise ValueError('linked material inputs cannot be optimized')
        socket.default_value = value
    elif kind == 'scene' and prop == 'exposure':
        bpy.context.scene.view_settings.exposure = value
    elif kind == 'world' and prop in {'Color', 'Strength'}:
        backgrounds = [n for n in bpy.context.scene.world.node_tree.nodes if n.type == 'BACKGROUND']
        if len(backgrounds) != 1 or backgrounds[0].inputs[prop].is_linked:
            raise ValueError('world must have one unlinked Background')
        backgrounds[0].inputs[prop].default_value = value
    elif kind == 'light' and prop in {'energy', 'color', 'size', 'location', 'rotation_euler'}:
        obj = bpy.data.objects[action['name']]
        if obj.type != 'LIGHT':
            raise ValueError('target must be a light')
        setattr(obj if prop in {'location', 'rotation_euler'} else obj.data, prop, value)
    else:
        raise ValueError('unsupported appearance action')


def main():
    request_path = Path(sys.argv[sys.argv.index('--')+1])
    request = json.loads(request_path.read_text(encoding='utf-8'))
    bpy.ops.wm.open_mainfile(filepath=request['blend'])
    scene = bpy.context.scene
    before = fingerprint(scene)
    for action in request['state']:
        apply(action)
    bpy.context.view_layer.update()
    after = fingerprint(scene)
    if before != after or (request.get('fingerprint') and after != request['fingerprint']):
        raise ValueError('geometry or camera changed')
    scene.render.image_settings.file_format = 'PNG'
    scene.render.image_settings.color_mode = 'RGB'
    scene.render.image_settings.color_depth = '8'
    scene.render.filepath = request['render']
    if scene.render.engine == 'CYCLES':
        scene.cycles.seed = 0
        scene.cycles.use_animated_seed = False
        scene.cycles.samples = request['samples']
    bpy.ops.render.render(write_still=True)
    if fingerprint(scene) != after:
        raise ValueError('geometry or camera changed during rendering')
    if request.get('save_blend'):
        bpy.ops.wm.save_as_mainfile(filepath=request['save_blend'])
    Path(request['receipt']).write_text(json.dumps({'fingerprint': after,
        'state': request['state'], 'render': request['render'],
        'blender_version': bpy.app.version_string}), encoding='utf-8')


if __name__ == '__main__':
    main()
