import py_compile

import numpy as np

from photara_forge.blender_backend.executor import find_blender_executable
from photara_forge.blender_backend.exporter import export_for_blender
from photara_forge.blender_backend.validation import _select_normal_convention
from photara_forge.datasets.fixtures import make_mug_scene, make_reference_cameras


def test_blender_export_writes_assets_and_compilable_script(tmp_path) -> None:
    scene = make_mug_scene()
    cameras = make_reference_cameras(64, 64)
    result = export_for_blender(scene, cameras, tmp_path / "blender")
    assert result["status"] == "script_written"
    script_path = tmp_path / "blender" / "build_scene.py"
    assert script_path.exists()
    py_compile.compile(str(script_path), doraise=True)
    text = script_path.read_text(encoding="utf-8")
    assert "PHOTARA_FORGE_BLENDER_DONE" in text
    assert "configure_pass_output" in text
    assert "blender_rotation" in text
    assert 'forward_axis="Y", up_axis="Z"' in text
    assert "compositing_node_group" in text
    assert "collect_pass_files" in text
    for part_id in scene.parts:
        assert (tmp_path / "blender" / "assets" / "parts" / f"{part_id}.obj").exists()
    assert (tmp_path / "blender" / "export_manifest.json").exists()


def test_missing_blender_binary_is_reported() -> None:
    assert find_blender_executable("definitely-not-a-real-blender-binary") is None


def test_blender_world_normals_convert_to_camera_space() -> None:
    camera = make_reference_cameras(32, 32)["front"]
    world_normal = np.tile(np.array([0.0, -1.0, 0.0]), (4, 4, 1))
    reference = world_normal @ camera.rotation.T
    mask = np.ones((4, 4), dtype=bool)
    converted, convention = _select_normal_convention(
        world_normal, camera.rotation, reference, mask
    )
    assert convention == "world_to_camera"
    assert np.allclose(converted, reference)


def test_generated_camera_intrinsics_roundtrip(tmp_path):
    """Exercise actual generated assignments for off-centre anisotropic cameras."""
    import ast
    from types import SimpleNamespace as NS
    scene=make_mug_scene()
    cameras=make_reference_cameras(64,48)
    result=export_for_blender(scene,cameras,tmp_path/'export')
    source=(tmp_path/'export'/'build_scene.py').read_text()
    tree=ast.parse(source)
    fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='render_all')
    loop=next(n for n in fn.body if isinstance(n,ast.For))
    assignments=[]
    for node in loop.body:
        if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Attribute):
            text=ast.unparse(node)
            if 'scene.camera =' in text:
                break
            assignments.append(node)
        elif isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name) and node.targets[0].id=='camera_data':
            assignments.append(node)
    for width,height,fx,fy,cx,cy in [(640,480,700,530,290,210),(300,600,350,500,170,340)]:
        camera=dict(width=width,height=height,fx=fx,fy=fy,cx=cx,cy=cy)
        data=NS()
        render=NS()
        env=dict(scene=NS(render=render),camera=camera,name='test',bpy=NS(data=NS(objects={'test':NS(data=data)})))
        exec(compile(ast.Module(body=assignments,type_ignores=[]),'generated','exec'),env)
        aspect=render.pixel_aspect_y/render.pixel_aspect_x
        recovered_cx=(width-1)/2-data.shift_x*width
        recovered_cy=(height-1)/2+data.shift_y*width/aspect
        for x,y,z in [(.1,.2,2),(-.3,.1,1)]:
            np.testing.assert_allclose([fx*x/z+recovered_cx,fx/aspect*y/z+recovered_cy],
                                       [fx*x/z+cx,fy*y/z+cy],atol=1e-10)
        assert (render.resolution_x,render.resolution_y)==(width,height)


def test_saved_scene_restores_first_reference_camera(tmp_path):
    import ast
    result=export_for_blender(make_mug_scene(),make_reference_cameras(32,48),tmp_path/'export')
    tree=ast.parse((tmp_path/'export'/'build_scene.py').read_text())
    main=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main')
    names=[ast.unparse(n) for n in main.body]
    restore=next(i for i,x in enumerate(names) if 'scene.camera = bpy.data.objects[first_name]' in x)
    save=next(i for i,x in enumerate(names) if 'save_as_mainfile' in x)
    assert restore<save
    assert any('scene.render.resolution_y = int(first' in x for x in names[restore:save])
