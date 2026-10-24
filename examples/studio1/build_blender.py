import os
"""Assemble exported Forge meshes, materials and camera; render actual Blender views."""
import bpy, json, math
from pathlib import Path
from mathutils import Matrix,Vector
ROOT=Path(os.environ.get('PHOTARA_SCENE_OUT', 'outputs/studio1_scene')).resolve()
manifest=json.loads((ROOT/'recipe_manifest.json').read_text());fit=json.loads((ROOT/'fit.json').read_text())
bpy.ops.wm.read_factory_settings(use_empty=True)
scene=bpy.context.scene
scene.unit_settings.system='METRIC'
palette={'cabinet':(.57,.63,.61),'frame':(.16,.22,.21),'slate':(.018,.030,.025),'sink':(.008,.017,.016),'dark':(.012,.020,.018),'rack':(.055,.09,.075),'aluminum':(.47,.55,.52),'metal':(.55,.59,.58),'white':(.83,.87,.84),'red':(.36,.003,.006),'green':(.02,.12,.07),'gray':(.30,.33,.32),'ivory':(.84,.84,.72),'glass_dark':(.11,.19,.17),'tile':(.57,.61,.54),'wall':(.73,.75,.71),'grout':(.37,.41,.36)}
mats={}
for name,col in palette.items():
 m=bpy.data.materials.new(name);m.diffuse_color=(*col,1);m.use_nodes=True;p=m.node_tree.nodes.get('Principled BSDF');p.inputs['Base Color'].default_value=(*col,1);p.inputs['Roughness'].default_value=.38
 if name in ['metal','aluminum']:p.inputs['Metallic'].default_value=.85;p.inputs['Roughness'].default_value=.22
 if name in ['red','white']:p.inputs['Roughness'].default_value=.25
 if name=='slate':
  nodes=m.node_tree.nodes;links=m.node_tree.links;n=nodes.new('ShaderNodeTexNoise');n.inputs['Scale'].default_value=65;n.inputs['Detail'].default_value=3;b=nodes.new('ShaderNodeBump');b.inputs['Strength'].default_value=.12;b.inputs['Distance'].default_value=.015;links.new(n.outputs['Fac'],b.inputs['Height']);links.new(b.outputs['Normal'],p.inputs['Normal']);p.inputs['Roughness'].default_value=.32
 mats[name]=m
collections={}
for name in sorted(set(manifest['groups'].values())):
 coll=bpy.data.collections.new(name);scene.collection.children.link(coll);collections[name]=coll
for part,material in manifest['materials'].items():
 bpy.ops.wm.obj_import(filepath=str(ROOT/'assets'/(part+'.obj')),forward_axis='Y',up_axis='Z')
 for obj in list(bpy.context.selected_objects):
  obj.name=part;obj.data.materials.clear();obj.data.materials.append(mats[material]);obj['semantic_part_id']=part
  for c in list(obj.users_collection):c.objects.unlink(obj)
  collections[manifest['groups'][part]].objects.link(obj)
  if 'floor_joint' not in part and material not in ['tile','wall']:
   bevel=obj.modifiers.new('Edge highlights','BEVEL');bevel.width=.003 if material=='cabinet' else .0015;bevel.segments=2
  if material in ['metal','white','red']:
   for poly in obj.data.polygons:poly.use_smooth=True
# Exact OpenCV to Blender camera conversion, using square pixels.
c=fit['camera'];r=Matrix(c['rotation']);conv=Matrix(((1,0,0),(0,-1,0),(0,0,-1)));br=conv@r
camdata=bpy.data.cameras.new('Reference camera');camera=bpy.data.objects.new('Reference camera',camdata);scene.collection.objects.link(camera)
world=br.transposed().to_4x4();world.translation=-(r.transposed()@Vector(c['translation']));camera.matrix_world=world
camdata.type='PERSP';camdata.sensor_fit='HORIZONTAL';camdata.sensor_width=36;camdata.lens=c['fx']*36/c['width'];camdata.clip_end=100
camdata.shift_x=-(c['cx']-(c['width']-1)/2)/c['width'];camdata.shift_y=(c['cy']-(c['height']-1)/2)/c['width']
scene.camera=camera;scene.render.resolution_x=c['width'];scene.render.resolution_y=c['height'];scene.render.resolution_percentage=100
scene.render.image_settings.file_format='PNG'
scene.world=bpy.data.worlds.new('Laboratory world')
scene.world.color=(.55,.55,.55)
scene.world.use_nodes=True;scene.world.node_tree.nodes['Background'].inputs[0].default_value=(.68,.73,.78,1);scene.world.node_tree.nodes['Background'].inputs[1].default_value=.5

def area(name,loc,power,size,color):
 data=bpy.data.lights.new(name,'AREA');data.energy=power;data.shape='DISK';data.size=size;data.color=color
 ob=bpy.data.objects.new(name,data);scene.collection.objects.link(ob);ob.location=loc;ob.rotation_euler=(Vector((.5,1.5,.9))-ob.location).to_track_quat('-Z','Y').to_euler()
area('Ceiling softbox',(1,1.2,3.15),450,4,(1,.97,.9));area('Window fill',(4,-2,2.9),650,4,(.88,.94,1));area('Rear fill',(-2,3.8,2.9),250,3,(1,1,.95))
scene.render.engine='CYCLES';scene.cycles.samples=32;scene.cycles.use_denoising=True
try:
 prefs=bpy.context.preferences.addons['cycles'].preferences
 prefs.compute_device_type='CUDA';prefs.get_devices()
 for dev in prefs.devices:dev.use=dev.type=='CUDA'
 if any(d.use for d in prefs.devices):scene.cycles.device='GPU'
except Exception:pass
scene.view_settings.view_transform='AgX'
scene.view_settings.exposure=-.65
# Make the reference visible in the camera editor without baking it onto geometry.
img=bpy.data.images.load(os.environ['PHOTARA_REFERENCE_IMAGE']);img.pack();camdata.show_background_images=True;bg=camdata.background_images.new();bg.image=img;bg.alpha=.20;bg.display_depth='BACK'
for a in bpy.context.screen.areas:
 if a.type=='VIEW_3D':a.spaces.active.region_3d.view_perspective='CAMERA'
scene.render.filepath=str(ROOT/'reference_render.png')
bpy.ops.wm.save_as_mainfile(filepath=str(ROOT/'laboratory.blend'))
bpy.ops.render.render(write_still=True)
# A second view checks the completed backs and scene arrangement.
ob=bpy.data.objects.new('Overview camera',bpy.data.cameras.new('Overview camera'));scene.collection.objects.link(ob);ob.location=(6,-6,5.3);ob.rotation_euler=(Vector((.1,1.4,.9))-ob.location).to_track_quat('-Z','Y').to_euler();ob.data.lens=40
scene.camera=ob;collections['room'].hide_render=True;scene.render.filepath=str(ROOT/'overview.png');bpy.ops.render.render(write_still=True)
collections['room'].hide_render=False;scene.camera=camera
# Portable geometry export from finished Blender scene.
bpy.ops.object.select_all(action='DESELECT')
for obj in bpy.data.objects:
 if obj.type=='MESH' and manifest['groups'].get(obj.name)!='room':obj.select_set(True)
bpy.ops.export_scene.gltf(filepath=str(ROOT/'laboratory.glb'),use_selection=True,export_format='GLB')
bpy.ops.object.select_all(action='DESELECT')
bpy.ops.wm.save_as_mainfile(filepath=str(ROOT/'laboratory.blend'))
print('LABORATORY_COMPLETE',flush=True)
