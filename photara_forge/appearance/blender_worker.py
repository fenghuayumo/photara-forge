"""Executed by Blender only. Apply an allowlisted appearance state and render."""
import hashlib
import json
import math
from pathlib import Path
import sys

import bpy

# This file also runs as a standalone Blender script outside the project Python.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from photara_forge.appearance.material_priors import (
    MATERIAL_INPUT_SIZES, normalize_material_priors, guard_material_action,
)


def initialize_materials(assessments):
    priors = normalize_material_priors([
        {k: v for k, v in p.items() if k != 'assessment_status'} for p in assessments])
    # Validate every binding before modifying any shader or material slot.
    for prior in priors:
        for name in prior['objects']:
            obj = bpy.context.scene.objects.get(name)
            if obj is None or obj.type not in {'MESH', 'CURVE', 'SURFACE', 'META', 'FONT'}:
                raise ValueError('unknown material surface object: ' + name)
            if len(obj.data.materials) > 1:
                raise ValueError('split mixed-material objects into explicit surface bindings: ' + name)
        material = bpy.data.materials.get(prior['material_name'])
        if material is not None:
            for obj in bpy.context.scene.objects:
                if obj.name not in prior['objects'] and any(s.material == material for s in obj.material_slots):
                    raise ValueError('material prior would change an unassigned object: ' + obj.name)
    for prior in priors:
        material = bpy.data.materials.get(prior['material_name']) or bpy.data.materials.new(prior['material_name'])
        material.use_nodes = True
        nodes = material.node_tree.nodes
        nodes.clear()
        shader = nodes.new('ShaderNodeBsdfPrincipled')
        output = nodes.new('ShaderNodeOutputMaterial')
        material.node_tree.links.new(shader.outputs['BSDF'], output.inputs['Surface'])
        for prop, value in prior['initial'].items():
            if prop not in shader.inputs:
                raise ValueError('Blender does not support material input: ' + prop)
            shader.inputs[prop].default_value = value
        if prior.get('base_color_texture'):
            texture=nodes.new('ShaderNodeTexImage');texture.image=bpy.data.images.load(str(prior['base_color_texture']),check_existing=True);texture.image.pack();texture.extension='REPEAT'
            coords=nodes.new('ShaderNodeTexCoord');separate=nodes.new('ShaderNodeSeparateXYZ');links=material.node_tree.links
            combine=nodes.new('ShaderNodeCombineXYZ')
            mapping=prior.get('texture_mapping','object_spherical')
            if mapping in {'generated_xy','generated_xz'}:
                links.new(coords.outputs['Generated'],separate.inputs[0])
                links.new(separate.outputs['X'],combine.inputs['X'])
                links.new(separate.outputs['Y' if mapping=='generated_xy' else 'Z'],combine.inputs['Y'])
            else:
                normalize=nodes.new('ShaderNodeVectorMath');normalize.operation='NORMALIZE'
                links.new(coords.outputs['Object'],normalize.inputs[0]);links.new(normalize.outputs['Vector'],separate.inputs[0])
                angle=nodes.new('ShaderNodeMath');angle.operation='ARCTAN2';links.new(separate.outputs['Y'],angle.inputs[0]);links.new(separate.outputs['X'],angle.inputs[1])
                u=nodes.new('ShaderNodeMath');u.operation='DIVIDE';u.inputs[1].default_value=2*math.pi;links.new(angle.outputs[0],u.inputs[0])
                asin=nodes.new('ShaderNodeMath');asin.operation='ARCSINE';links.new(separate.outputs['Z'],asin.inputs[0]);divide=nodes.new('ShaderNodeMath');divide.operation='DIVIDE';divide.inputs[1].default_value=math.pi;links.new(asin.outputs[0],divide.inputs[0]);v=nodes.new('ShaderNodeMath');v.operation='ADD';v.inputs[1].default_value=.5;links.new(divide.outputs[0],v.inputs[0])
                links.new(u.outputs[0],combine.inputs['X']);links.new(v.outputs[0],combine.inputs['Y'])
            links.new(combine.outputs[0],texture.inputs['Vector']);links.new(texture.outputs['Color'],shader.inputs['Base Color'])
        material.diffuse_color = prior['initial']['Base Color']
        material['photara_material_category'] = prior['category']
        material['photara_visual_confidence'] = prior['confidence']
        material['photara_visual_evidence'] = json.dumps(prior['evidence'])
        material['photara_part_id'] = prior['part_id']
        for name in prior['objects']:
            obj = bpy.context.scene.objects[name]
            if obj.data.users > 1:
                obj.data = obj.data.copy()
            obj.data.materials.clear()
            obj.data.materials.append(material)
    return [{'id': p['id'], 'part_id': p['part_id'], 'objects': p['objects'],
             'material_name': p['material_name'], 'category': p['category'],
             'confidence': p['confidence']} for p in priors]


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
        if prop not in MATERIAL_INPUT_SIZES:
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
    material_bindings = initialize_materials(request.get('material_priors', []))
    for action in request['state']:
        guard_material_action(action, material_bindings)
        apply(action)
    bpy.context.view_layer.update()
    after = fingerprint(scene)
    if before != after or (request.get('fingerprint') and after != request['fingerprint']):
        raise ValueError('geometry or camera changed')
    world_geometry = {}
    graph = bpy.context.evaluated_depsgraph_get()
    names = {c[k] for c in request.get('spatial_constraints', []) for k in ['source', 'target']}
    names.update(request.get('required_supports', []))
    names.update(request.get('inspection_objects', []))
    for name in names:
        obj = scene.objects.get(name)
        if obj is not None and obj.type == 'MESH':
            evaluated = obj.evaluated_get(graph)
            mesh = evaluated.to_mesh()
            try:
                world_geometry[name] = [list(evaluated.matrix_world @ v.co) for v in mesh.vertices]
            finally:
                evaluated.to_mesh_clear()
    scene.render.image_settings.file_format = 'PNG'
    scene.render.image_settings.color_mode = 'RGB'
    scene.render.image_settings.color_depth = '8'
    scene.render.filepath = request['render']
    if scene.render.engine == 'CYCLES':
        scene.cycles.seed = 0
        scene.cycles.use_animated_seed = False
        scene.cycles.samples = request['samples']
    ids = {}
    bpy.ops.render.render(write_still=True)
    if fingerprint(scene) != after:
        raise ValueError('geometry or camera changed during rendering')
    if request.get('save_blend'):
        bpy.ops.wm.save_as_mainfile(filepath=request['save_blend'])
    palette = {}
    if request.get('object_ids'):
        # A separate flat Workbench visibility render encodes actual Blender
        # object identities, avoiding version-dependent Cycles EXR pass names.
        # Beauty is already saved. Diagnostic settings never enter saved blends.
        scene.render.engine = 'BLENDER_WORKBENCH'
        scene.display.render_aa = 'OFF'
        scene.render.dither_intensity = 0
        shading = scene.display.shading
        shading.light = 'FLAT'
        shading.color_type = 'OBJECT'
        shading.show_shadows = False
        shading.show_cavity = False
        shading.show_specular_highlight = False
        shading.show_object_outline = False
        scene.render.film_transparent = True
        scene.render.image_settings.color_mode = 'RGBA'
        scene.view_settings.view_transform = 'Standard'
        scene.view_settings.look = 'None'
        scene.view_settings.exposure = 0
        scene.view_settings.gamma = 1
        def linear(v):
            v = v/255
            return v/12.92 if v <= .04045 else ((v+.055)/1.055)**2.4
        for i, obj in enumerate(sorted((o for o in scene.objects if o.type in
                                       {'MESH', 'CURVE', 'SURFACE', 'META', 'FONT'}), key=lambda o: o.name), 1):
            if i > 4095:
                raise ValueError('too many objects for encoded visibility masks')
            # 16 levels per channel, spaced by 16 to separate identities.
            rgb = [8+16*((i >> shift)&15) for shift in (0,4,8)]
            obj.color = (*[linear(v) for v in rgb],1)
            ids[obj.name] = i
            palette[str(i)] = rgb
        scene.render.filepath = request['object_ids']
        bpy.ops.render.render(write_still=True)
    Path(request['receipt']).write_text(json.dumps({'fingerprint': after,
        'material_initialization': material_bindings,
        'state': request['state'], 'render': request['render'],
        'object_ids': ids, 'object_palette': palette,
        'world_geometry': world_geometry,
        'mask_backend': 'blender_workbench_opaque_visibility',
        'blender_version': bpy.app.version_string}), encoding='utf-8')


if __name__ == '__main__':
    main()
