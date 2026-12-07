"""Replay the tabletop service experiment's existing cache in Blender."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from photara_forge.video_sim.service_cache import ServiceCache


def build_playback(cache):
    import bpy
    from mathutils import Matrix, Vector

    source = bpy.context.scene
    missing = sorted(set(cache.visuals).difference(source.objects.keys()))
    if missing:
        raise ValueError(f"Source scene is missing {len(missing)} cache objects: {missing[:5]}")
    source.frame_set(1)
    graph = bpy.context.evaluated_depsgraph_get()
    scene = bpy.data.scenes.new("Tabletop service playback")
    scene.render.fps = cache.fps
    scene.frame_start, scene.frame_end = 1, cache.frames
    scene.world = source.world
    scene.render.engine = source.render.engine
    scene.view_settings.view_transform = source.view_settings.view_transform
    groups = {}
    affine_root = None
    if cache.per_frame_visuals:
        affine_root = bpy.data.objects.new("Cached asset transforms", None)
        scene.collection.objects.link(affine_root)
    for name, owner in cache.visuals.items():
        orig = source.objects[name]
        dep = orig.evaluated_get(graph)
        mesh = bpy.data.meshes.new_from_object(dep, preserve_all_data_layers=True, depsgraph=graph)
        obj = bpy.data.objects.new(f"{name} · playback", mesh)
        scene.collection.objects.link(obj)
        base = np.array(dep.matrix_world)
        if owner == 'static':
            obj.matrix_world = Matrix(base)
        else:
            if owner not in groups:
                pivot = bpy.data.objects.new(f"{owner} · solved", None)
                scene.collection.objects.link(pivot)
                groups[owner] = pivot
                if affine_root is not None and not owner.startswith('G1::'):
                    pivot.parent = affine_root
            obj.parent = groups[owner]
            if owner in cache.calibration:
                mesh.transform(Matrix(cache.calibration[owner] @ base))
                obj.matrix_basis = Matrix.Identity(4)
            elif affine_root is not None and groups[owner].parent == affine_root:
                obj.matrix_parent_inverse = Matrix(base)
                obj.matrix_basis = Matrix.Identity(4)
            elif owner in cache.link_indices:
                obj.matrix_basis = Matrix(np.linalg.solve(cache.reference[owner], base))
            else:
                obj.matrix_basis = Matrix(base)

    for lamp in source.objects:
        if lamp.type == 'LIGHT' and not lamp.hide_render:
            copy = bpy.data.objects.new(f"{lamp.name} · playback", lamp.data)
            scene.collection.objects.link(copy)
            copy.matrix_world = lamp.evaluated_get(graph).matrix_world.copy()

    mesh = bpy.data.meshes.new('Solved towel midsurface')
    mesh.from_pydata(cache.towel_rest.tolist(), [], cache.towel_faces.tolist())
    towel = bpy.data.objects.new('Towel · FEM', mesh)
    scene.collection.objects.link(towel)
    old_towel = source.objects.get('Towel | gravity and contact bake')
    if old_towel and old_towel.active_material:
        mesh.materials.append(old_towel.active_material)
    for poly in mesh.polygons:
        poly.use_smooth = True
    solid = towel.modifiers.new('Fold thickness', 'SOLIDIFY')
    solid.thickness = .002
    solid.offset = 0
    cloth_thickness = towel.vertex_groups.new(name="Available shell thickness")
    solid.vertex_group = cloth_thickness.name
    solid.thickness_vertex_group = 0
    table_frame = cache.table
    table_size = np.array([1.22951, .59881])

    watermesh = bpy.data.meshes.new('DFSPH particles')
    watermesh.from_pydata(cache.water_frames[0].tolist(), [], [])
    water = bpy.data.objects.new('Water · DFSPH', watermesh)
    scene.collection.objects.link(water)
    # Instance grains provide a preview. The stored centres and radius support surface reconstruction.
    graph_nodes = bpy.data.node_groups.new('Show simulated water particles', 'GeometryNodeTree')
    graph_nodes.interface.new_socket(name='Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')
    graph_nodes.interface.new_socket(name='Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    nodes = graph_nodes.nodes
    geometry_input = nodes.new('NodeGroupInput')
    geometry_output = nodes.new('NodeGroupOutput')
    grain = nodes.new('GeometryNodeMeshIcoSphere')
    grain.inputs['Radius'].default_value = cache.water_radius
    grain.inputs['Subdivisions'].default_value = 1
    material = bpy.data.materials.new('DFSPH water · preview')
    material.diffuse_color = (.08, .35, .48, 1)
    material.use_nodes = True
    bsdf = material.node_tree.nodes.get('Principled BSDF')
    bsdf.inputs['Base Color'].default_value = (.52, .80, .94, 1)
    bsdf.inputs['Transmission Weight'].default_value = .88
    bsdf.inputs['Roughness'].default_value = .08
    bsdf.inputs['IOR'].default_value = 1.333
    assign = nodes.new('GeometryNodeSetMaterial')
    assign.inputs['Material'].default_value = material
    instances = nodes.new('GeometryNodeInstanceOnPoints')
    graph_nodes.links.new(geometry_input.outputs['Geometry'], instances.inputs['Points'])
    graph_nodes.links.new(grain.outputs['Mesh'], assign.inputs['Geometry'])
    graph_nodes.links.new(assign.outputs['Geometry'], instances.inputs['Instance'])
    graph_nodes.links.new(instances.outputs['Instances'], geometry_output.inputs['Geometry'])
    water.modifiers.new('Particle preview', 'NODES').node_group = graph_nodes

    cam = bpy.data.cameras.new('Overview')
    overview = bpy.data.objects.new('Overview · simulation', cam)
    scene.collection.objects.link(overview)
    overview.location = (-1.64, 1.92, 1.54)
    overview.rotation_euler = (Vector((.02, .5, .73)) - overview.location).to_track_quat('-Z', 'Y').to_euler()
    cam.lens = 35
    scene.camera = overview

    def service_frame(target, _depsgraph=None):
        if target != scene:
            return
        index = min(max(target.frame_current - 1, 0), cache.frames - 1)
        for owner, pivot in groups.items():
            value = Matrix(cache.transform(owner, index))
            if affine_root is not None and pivot.parent == affine_root:
                # Parent inverse preserves the fitted plate's full affine transform.
                pivot.matrix_parent_inverse = value
            else:
                pivot.matrix_world = value
        vertices = cache.towel_at(index)
        mesh.vertices.foreach_set("co", np.asarray(vertices, dtype=np.float32).ravel())
        local = (vertices - table_frame[:3, 3]) @ table_frame[:3, :3]
        inside = np.all((local[:, :2] >= 0) & (local[:, :2] <= table_size), axis=1)
        shell_weights = np.ones(len(vertices))
        shell_weights[inside] = np.clip((local[inside, 2] - .00005) / .001, 0, 1)
        for vertex, weight in enumerate(shell_weights):
            cloth_thickness.add([vertex], float(weight), "REPLACE")
        mesh.update()

        points, visible = cache.water_at(index)
        points[~visible] = [0, 0, -1000]
        watermesh.vertices.foreach_set("co", points.ravel())
        watermesh.update()

    bpy.app.handlers.frame_change_pre.append(service_frame)
    if bpy.context.window:
        bpy.context.window.scene = scene
    scene.frame_set(1)
    return scene


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--inspect", action="store_true", help="Print cache metadata without launching Blender")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else None)
    cache = ServiceCache(args.cache)
    if args.inspect:
        print(json.dumps(cache.summary(), indent=2))
        return
    scene = build_playback(cache)
    print(f"Service playback ready ({scene.frame_end} frames): {scene.name}", flush=True)


if __name__ == "__main__":
    main()
