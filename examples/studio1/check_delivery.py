import os
import bpy,json
from pathlib import Path
r=Path(os.environ.get('PHOTARA_SCENE_OUT', 'outputs/studio1_scene')).resolve()
bpy.ops.wm.open_mainfile(filepath=str(r/'laboratory.blend'))
parts=[o for o in bpy.data.objects if o.type=='MESH']
assert len(parts)==205
assert bpy.context.scene.camera.name=='Reference camera'
assert bpy.data.images.get('studio1.png').packed_file is not None
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=str(r/'laboratory.glb'))
count=sum(o.type=='MESH' for o in bpy.data.objects)
assert count>100
(r/'delivery_check.json').write_text(json.dumps({'blend_reopened':True,'blend_mesh_objects':205,'reference_image_packed':True,'glb_reimported':True,'glb_mesh_objects':count},indent=2))
print('DELIVERY_CHECK_OK',count)
