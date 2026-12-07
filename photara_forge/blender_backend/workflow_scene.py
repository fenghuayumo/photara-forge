"""Prepare an exported verification scene for PBR fitting and top inspection."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess

import numpy as np

from photara_forge.blender_backend.executor import find_blender_executable


def prepare_workflow_scene(blend, out_dir, *, lights, blender=None):
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    names = set()
    for light in lights:
        if light['name'] in names or light['type'] not in {'AREA', 'POINT', 'SUN'}:
            raise ValueError('lights need unique names and AREA/POINT/SUN types')
        names.add(light['name'])
        for key in ('location', 'rotation_euler', 'color'):
            value = np.asarray(light[key], dtype=float)
            if value.shape != (3,) or not np.isfinite(value).all():
                raise ValueError('light '+key+' must be a finite XYZ/RGB vector')
        if not np.isfinite(light['energy']) or light['energy'] < 0:
            raise ValueError('light energy must be finite and nonnegative')
        if not np.isfinite(light.get('size', 1.)) or light.get('size', 1.) <= 0:
            raise ValueError('light size must be positive')
        if any(c < 0 or c > 1 for c in light['color']):
            raise ValueError('light color must be in 0..1')
    request = dict(source=str(Path(blend).resolve()), blend=str(out/'scene.blend'),
                   top=str(out/'top.png'), lights=lights)
    (out/'request.json').write_text(json.dumps(request, indent=2), encoding='utf-8')
    script = out/'prepare_scene.py'
    script.write_text('''import bpy, json, sys
from mathutils import Vector
request = json.load(open(sys.argv[sys.argv.index('--')+1], encoding='utf-8'))
bpy.ops.wm.open_mainfile(filepath=request['source'])
scene = bpy.context.scene
scene.render.engine = 'CYCLES'
scene.cycles.samples = 16
scene.cycles.seed = 0
scene.cycles.use_animated_seed = False
scene.render.film_transparent = False
scene.render.image_settings.file_format = 'PNG'
scene.render.image_settings.color_mode = 'RGB'
scene.world.use_nodes = True
background = scene.world.node_tree.nodes.get('Background')
background.inputs['Color'].default_value = (0.5,0.5,0.5,1)
background.inputs['Strength'].default_value = 0.3
for spec in request['lights']:
    if scene.objects.get(spec['name']):
        raise ValueError('light name collides with an existing scene object')
    data = bpy.data.lights.new(spec['name'], spec['type'])
    obj = bpy.data.objects.new(spec['name'], data)
    scene.collection.objects.link(obj)
    obj.location = spec['location']
    obj.rotation_euler = spec['rotation_euler']
    data.energy = spec['energy']
    data.color = spec['color']
    if spec['type'] == 'AREA':
        data.size = spec.get('size', 1.0)
bpy.ops.wm.save_as_mainfile(filepath=request['blend'])
# Render an actual Blender top view, without changing the saved reference camera.
vertices = [o.matrix_world @ Vector(v) for o in scene.objects if o.type == 'MESH' for v in o.bound_box]
low = Vector(tuple(min(v[i] for v in vertices) for i in range(3)))
high = Vector(tuple(max(v[i] for v in vertices) for i in range(3)))
center = (low+high)/2
data = bpy.data.cameras.new('workflow_top_inspection')
camera = bpy.data.objects.new('workflow_top_inspection', data)
scene.collection.objects.link(camera)
span = max(high.x-low.x, high.y-low.y, high.z-low.z, 0.1)
camera.location = center+Vector((0,0,span*2))
camera.rotation_euler = (0,0,0)
data.type = 'ORTHO'
data.ortho_scale = span*1.2
data.clip_end = span*10
scene.camera = camera
scene.render.resolution_x = scene.render.resolution_y = 768
scene.render.resolution_percentage = 100
scene.render.pixel_aspect_x = scene.render.pixel_aspect_y = 1
scene.render.filepath = request['top']
bpy.ops.render.render(write_still=True)
''', encoding='utf-8')
    executable = find_blender_executable(blender)
    if not executable:
        raise ValueError('Blender executable required')
    process = subprocess.run([executable, '-b', '--factory-startup', '--python-exit-code', '1',
        '--python', str(script), '--', str(out/'request.json')], capture_output=True, text=True, timeout=600)
    (out/'blender.log').write_text(process.stdout+'\n'+process.stderr, encoding='utf-8')
    if process.returncode:
        raise RuntimeError('Blender scene preparation failed; inspect '+str(out/'blender.log'))
    if not (out/'scene.blend').is_file() or not (out/'top.png').is_file():
        raise RuntimeError('Blender scene preparation did not produce blend and top inspection')
    return request
