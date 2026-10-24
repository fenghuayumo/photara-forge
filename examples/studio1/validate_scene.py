import os
import json,hashlib
from pathlib import Path
import numpy as np
import cv2
from PIL import Image
from photara_forge.scene.graph import SceneGraph,PartNode
from photara_forge.scene.geometry import build_scene_meshes
from photara_forge.reference.camera import Camera
from photara_forge.renderer.software import render_meshes
from photara_forge.evaluator.silhouette import mask_metrics
from photara_forge.evaluator.boundary_distance import boundary_metrics
from photara_forge.evaluator.visualize import mask_overlay
from photara_forge.agent.modeling_skill import modeling_context
root=Path(os.environ.get('PHOTARA_SCENE_OUT', 'outputs/studio1_scene')).resolve();scene=SceneGraph.load(root/'scene.json');fit=json.load(open(root/'fit.json'));data=fit['camera'];scale=.5
for key in ['fx','fy']:data[key]*=scale
for key in ['cx','cy']:data[key]=(data[key]+.5)*scale-.5
data['width']=496;data['height']=368
# Preserve the exact resize mapping for the processed 768x570 source mask.
camera=Camera.from_dict(data)
mask=cv2.imread(str(Path(os.environ.get('PHOTARA_REFERENCE_DIR', 'outputs/studio1_moge2_reference'))/'mask.png'),0)>127
mask=cv2.resize(mask.astype(np.uint8),(496,368),interpolation=cv2.INTER_NEAREST)>0
meshes=build_scene_meshes(scene);main={n:m for n,m in meshes.items() if scene.metadata['groups'][n]=='island'}
r=render_meshes({n:m for n,m in meshes.items() if scene.metadata['groups'][n]!='room'},camera)
visible=np.isin(r.part_ids,[i+1 for i,n in enumerate(r.part_names) if n in main])
metric=mask_metrics(mask,visible);boundary=boundary_metrics(mask,visible)
Image.fromarray(mask_overlay(mask,visible)).save(root/'island_mask_comparison.png')
quality=json.load(open(root/'mesh_audit.json'))
result={'status':'needs_review','scope':'Single-view editable scene reconstruction; full scene not numerically certified.',
 'source':'SAM3 + MoGe2 prior + agent-directed parameterized construction + Blender render inspection',
 'part_count':len(scene.parts),'faces':sum(len(m.faces) for m in meshes.values()),
 'main_island_silhouette':metric,'main_island_boundary':boundary.to_dict() if boundary else None,
 'mesh_audit':{k:quality[k] for k in ['non_manifold_edges','boundary_edges','degenerate_faces','all_parts_watertight','all_parts_winding_consistent','loose_vertices','empty_parts']},
 'landmark_fit_rmse_px':fit['rmse_px'],'scale_assumption':fit['scale_assumption'],
 'limitations':['Only central island has a SAM reference mask; whole scene IoU is not available.','Camera is fitted to six manually selected island landmarks; these are not held-out validation.','MoGe2 depth is a prior. Editable cabinetry dimensions and camera were fit from photo cues; no claim of true metric recovery.','Back surfaces and room extent are inferred.','No autonomous external vision backend used; this run was directed by the current agent.','No inter-part attachment or self-intersection certification.'],
 'artifacts':{n:str((root/n).resolve()) for n in ['laboratory.blend','laboratory.glb','laboratory.obj','scene.json','reference_render.png','overview.png','mesh_audit.json','island_mask_comparison.png']}}
(root/'validation.json').write_text(json.dumps(result,indent=2))
(root/'modeling_skill.json').write_text(json.dumps(modeling_context(),indent=2))
plan={'source_image_sha256':hashlib.sha256(Path(os.environ['PHOTARA_REFERENCE_IMAGE']).read_bytes()).hexdigest(),'stages':[
 {'stage':'proportions','evidence':'six island corner landmarks; SAM mask; MoGe2 visible-surface prior','result':'camera fitted with explicit arbitrary physical scale'},
 {'stage':'parts_and_connections','evidence':'photo shows wall counter, storage, island, drying pegs, two shelf levels, two faucets, articulated exhaust and stool','result':'semantic parameterized scene exported as separate parts'},
 {'stage':'detail','evidence':'reference and rendered image inspected by current agent','repairs':['adjust wall cupboard width and front plane','shorten shelf span','smooth gooseneck','build hollow cabinet to prevent sink occlusion','move exhaust ahead of shelf and reduce funnel','darken worktop and red plastic']}
 ],'skill':modeling_context()['sha256'],'assumptions':scene.metadata['assumptions']}
(root/'modeling_plan.json').write_text(json.dumps(plan,indent=2))
print(json.dumps(result,indent=2))
