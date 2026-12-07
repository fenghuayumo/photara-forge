"""Multiview visual review with bounded actions and deterministic rollback.

The vision backend is a command receiving request.json and response.json paths.
It must actually inspect the image files listed in the request. No model SDK or
arbitrary generated Python is executed by the geometry engine.
"""
from __future__ import annotations
import json
import hashlib
from pathlib import Path
import subprocess
import numpy as np
from PIL import Image
from photara_forge.agent.controller import GeometryAgentController, ControllerConfig
from photara_forge.evaluator.report import score_report
from photara_forge.reference.bundle import ReferenceBundle
from photara_forge.reference.camera import Camera
from photara_forge.renderer.software import render_meshes
from photara_forge.scene.geometry import build_scene_meshes
from photara_forge.scene.graph import SceneGraph


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf-8')


def observation(scene, reference, directory, cameras=None, resolution=192):
    directory.mkdir(parents=True)
    meshes=build_scene_meshes(scene)
    if cameras is None:
        bounds=np.array([m.bounds for m in meshes.values()])
        low,high=bounds[:,0].min(0),bounds[:,1].max(0)
        centre=(low+high)/2
        radius=max(float(np.linalg.norm(high-low)),.01)*1.8
        directions={'front':(0,-1,.1),'right':(1,0,.1),'back':(0,1,.1),
                    'left':(-1,0,.1),'top':(.01,0,1),'oblique':(1,-1,.7)}
        cameras={name:Camera.from_look_at(name,centre+np.array(direction)/np.linalg.norm(direction)*radius,
            centre,width=resolution,height=resolution) for name,direction in directions.items()}
    images=[]
    for group, views in [('inspection',cameras),('reference',{n:v.camera for n,v in reference.items()})]:
        for index,(name,camera) in enumerate(views.items()):
            render=render_meshes(meshes,camera)
            shade=np.clip(.3+.7*np.abs(render.normal[...,2]),0,1)
            rgb=np.full((*render.mask.shape,3),245,dtype=np.uint8)
            rgb[render.mask]=(shade[render.mask,None]*np.array([155,180,205])).astype(np.uint8)
            path=directory/f'{group}_{index}.png'
            Image.fromarray(rgb).save(path)
            entry={'kind':group,'view':name,'render':str(path.resolve()),'camera':camera.to_dict(),
                   'has_reference_truth':group=='reference',
                   'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                   'foreground_pixels':int(render.mask.sum()),
                   'touches_frame':bool(render.mask[0].any() or render.mask[-1].any() or render.mask[:,0].any() or render.mask[:,-1].any())}
            if group=='reference':
                view=reference[name]
                target=directory/f'target_{index}.png'
                Image.fromarray(view.mask.astype(np.uint8)*255).save(target)
                entry['target_mask']=str(target.resolve())
                if view.rgb is not None:
                    photo=directory/f'photo_{index}.png'
                    Image.fromarray(view.rgb).save(photo)
                    entry['reference_rgb']=str(photo.resolve())
            images.append(entry)
    return images,cameras


def apply_actions(scene, actions):
    if not isinstance(actions,list) or not 1<=len(actions)<=8:
        raise ValueError('provide 1..8 bounded scalar actions')
    candidate=scene.clone()
    for action in actions:
        if set(action)!={'part_id','parameter','value'}:
            raise ValueError('action requires exactly part_id, parameter, value')
        part=candidate.part(action['part_id']); key=action['parameter']
        if key not in part.modifiable_parameters or key in part.protected_parameters or key not in part.parameter_bounds:
            raise ValueError('parameter is not explicitly editable with bounds')
        value=action['value']
        if isinstance(value,bool) or not isinstance(value,(float,int)) or not np.isfinite(value):
            raise ValueError('value must be a finite scalar')
        candidate.set_parameter(part.id,key,value)
    return candidate


def run_visual_alignment(scene_path, reference_path, out_dir, *, command=None, rounds=6,
                         resolution=192, review=None, timeout=180, search_budget=5,
                         acceptance_config=None):
    if type(rounds) is not int or rounds<1 or not 32<=resolution<=1024:
        raise ValueError('invalid iteration budget or inspection resolution')
    if review is None and (not isinstance(command,list) or not command or not all(isinstance(v,str) for v in command)):
        raise ValueError('a vision command argv list is required')
    if type(search_budget) is not int or not 1<=search_budget<=16:
        raise ValueError('search budget must be an integer in 1..16')
    out=Path(out_dir).resolve()
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError('output must be new or empty')
    scene=SceneGraph.load(scene_path)
    bundle=ReferenceBundle.load(reference_path)
    from photara_forge.experiments import _validate_parameterized_scene, _validate_scene_reference_frame
    _validate_parameterized_scene(scene); _validate_scene_reference_frame(scene,bundle)
    data=bundle.load_data(Path(reference_path).parent)
    controller=GeometryAgentController(scene,data,run_dir=out,config=acceptance_config or ControllerConfig(capture=False))
    best=controller._evaluate(scene).report
    score=score_report(best)
    if not np.isfinite(score): raise ValueError('nonfinite initial score')
    from photara_forge.agent.modeling_skill import modeling_context
    skill=modeling_context()
    write_json(out/'modeling_skill.json',skill)
    history=[]; cameras=None; stop='round_budget'; approved=False
    for iteration in range(rounds):
        directory=out/f'round_{iteration:03d}'; directory.mkdir(parents=True)
        scene.save(directory/'scene.json'); best.save(directory/'report.json')
        images,cameras=observation(scene,data,directory/'before',cameras,resolution)
        request={'phase':['proportions','parts_and_connections','detail'][min(2,iteration*3//rounds)],
            'modeling_skill':skill,'text_spec':bundle.text_spec,
            'scene':scene.to_dict(),'metrics':best.to_dict(),'images':images,'history':history,
            'instructions':'Inspect every image. Compare reference views to actual references; inspection-only views assess plausibility, not reconstruction truth. Diagnose volume, connections, symmetry and shape. Return JSON following modeling_skill.response and its operation catalog. Use bounded scalar actions or an atomic modeling plan. No code. done is permitted only after inspecting all views.'}
        request_path=directory/'request.json'; response_path=directory/'response.json'
        write_json(request_path,request)
        try:
            if review:
                response=review(request)
            else:
                process=subprocess.run([*command,str(request_path),str(response_path)],capture_output=True,text=True,timeout=timeout)
                (directory/'backend.log').write_text(process.stdout+'\n'+process.stderr,encoding='utf-8')
                if process.returncode: raise RuntimeError(f'vision backend exit {process.returncode}')
                response=json.loads(response_path.read_text(encoding='utf-8'))
            if not isinstance(response,dict) or not isinstance(response.get('diagnosis'),str) or type(response.get('done')) is not bool:
                raise ValueError('invalid visual diagnosis response')
            write_json(response_path,response)
            if response['done']:
                if response.get('actions') or response.get('operations'): raise ValueError('done response must have no modifications')
                approved=True; stop='visual_review_done'; break
            from photara_forge.agent.local_search import search_actions
            if response.get('operations') is not None:
                if response.get('actions'):
                    raise ValueError('choose actions or operations, not both')
                plan=response.get('plan')
                if (not isinstance(plan,dict) or plan.get('stage') not in {'proportions','parts_and_connections','detail'}
                    or not isinstance(plan.get('rationale'),str) or not plan['rationale'].strip()
                    or not isinstance(plan.get('evidence'),list) or not plan['evidence']
                    or not all(isinstance(e,str) and e.strip() for e in plan['evidence'])):
                    raise ValueError('modeling operations require stage, rationale and evidence')
                from photara_forge.agent.construction import apply_modeling_operations
                candidate=apply_modeling_operations(scene,response['operations'])
                outcome=controller._evaluate(candidate)
                candidate_score=score_report(outcome.report)
                eligible,reason=controller._judge(best,outcome.report,
                    controller._hard_violations(candidate,outcome.report),score,candidate_score)
                winner=dict(scene=candidate,outcome=outcome,score=candidate_score,
                    actions=response['operations'],reason=reason) if eligible else None
                receipt={'kind':'modeling_plan','plan':plan,'operations':response['operations'],
                         'eligible':eligible,'reason':reason,
                         'score':float(candidate_score) if np.isfinite(candidate_score) else None}
            else:
                winner,receipt=search_actions(scene,response.get('actions'),controller,best,budget=search_budget)
            write_json(directory/'search.json',receipt)
            record={'round':iteration,'accepted':winner is not None,
                    'reason':winner['reason'] if winner else 'no eligible local candidate',
                    'diagnosis':response['diagnosis'],'proposed_actions':response.get('operations',response.get('actions')),
                    'actions':winner['actions'] if winner else [],
                    'score_before':score,'score_after':winner['score'] if winner else score}
            if winner:
                candidate=winner['scene']
                candidate.version=scene.version+1; candidate.parent_version=scene.version
                # Rebuild and re-evaluate the serialized winner before committing it.
                candidate.save(directory/'candidate_scene.json')
                rebuilt=SceneGraph.load(directory/'candidate_scene.json')
                verified=controller._evaluate(rebuilt)
                verified_score=score_report(verified.report)
                valid,reason=controller._judge(best,verified.report,
                    controller._hard_violations(rebuilt,verified.report),score,verified_score)
                if not valid or not np.isclose(verified_score,winner['score'],rtol=0,atol=1e-10):
                    raise ValueError('local winner failed replay verification: '+reason)
                verified.report.save(directory/'candidate_report.json')
                observation(rebuilt,data,directory/'candidate_views',cameras,resolution)
                scene,best,score=rebuilt,verified.report,verified_score
        except Exception as exc:
            record={'round':iteration,'accepted':False,'reason':f'{type(exc).__name__}: {exc}'}
        history.append(record); write_json(directory/'decision.json',record)
    # Always provide a final review packet, including after the last accepted edit.
    images,_=observation(scene,data,out/'final_views',cameras,resolution)
    scene.save(out/'final_scene.json'); best.save(out/'final_report.json')
    acceptance=controller._acceptance(scene,best)
    result={'status':'passed' if approved and acceptance['passed'] else 'needs_review',
            'stop_reason':stop,'visual_approved':approved,'acceptance':acceptance,
            'search_budget':search_budget,'history':history,'score':score,'final_scene':str(out/'final_scene.json'),'images':images,
            'limitations':['Parameterized construction only; no arbitrary mesh editing or Boolean backend.',
                           'Inspection views without references assess plausibility only.',
                           'Final edits need a subsequent visual review before passing.']}
    write_json(out/'visual_result.json',result)
    return result
