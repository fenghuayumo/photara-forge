import py_compile

from photara_forge.blender_backend.executor import find_blender_executable
from photara_forge.blender_backend.exporter import export_for_blender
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
    for part_id in scene.parts:
        assert (tmp_path / "blender" / "assets" / "parts" / f"{part_id}.obj").exists()
    assert (tmp_path / "blender" / "export_manifest.json").exists()


def test_missing_blender_binary_is_reported() -> None:
    assert find_blender_executable("definitely-not-a-real-blender-binary") is None
