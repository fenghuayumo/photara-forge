"""Serial, resumable photo-to-scene workflow with explicit agent handoffs.

The agent supplies visual interpretation and modeling decisions as JSON. Native
tools execute perception, bounded repairs, layout, Blender audits and appearance
search. No missing response, exhausted budget or improved loss implies a pass.
"""
from __future__ import annotations

import copy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np

from photara_forge.agent.controller import ControllerConfig, GeometryAgentController
from photara_forge.agent.modeling_skill import modeling_context
from photara_forge.reference.bundle import ReferenceBundle
from photara_forge.scene.graph import SceneGraph

STAGES = ('interpretation', 'perception', 'perception_review', 'components',
          'assembly', 'layout', 'geometry', 'materials', 'lighting', 'acceptance')
_TOLERANCES = {'min_view_iou', 'max_final_depth_error', 'max_final_normal_error',
               'max_final_point_error', 'min_geometry_overlap'}
_RESPONSE_CONTRACTS = {
    'interpret_scene': {
        'inventory': {'assumptions': ['explicit uncertainty'], 'objects': [{
            'id': 'safe stable ID', 'label': 'object name', 'prompt': 'SAM text prompt',
            'evidence': ['image observation'], 'requires_support': 'boolean',
            'support_morphology': 'feet/frame/plinth/suspension/room surface with evidence',
            'surfaces': [{'id': 'globally unique safe ID', 'object_label': 'surface label',
                'category': 'supported PBR category', 'confidence': 'number in 0..1',
                'evidence': ['visual evidence'], 'alternatives': ['other supported categories']}]}]}},
    'model_object': {'scene': 'SceneGraph JSON: scene_id, units=m, up_axis=Z, parts keyed by globally unique ID; part fields and geometry families follow modeling_skill'},
    'refine_object': {'diagnosis': 'text', 'done': 'boolean; no modifications if true',
        'actions': 'bounded scalar actions OR operations and plan, following modeling_skill.response'},
    'assemble_scene': {
        'groups': [{'id': 'inventory object ID', 'parts': ['all component IDs'],
                    'bounds': {'x': '[low,high] delta containing zero; y/z/yaw_deg also allowed'}}],
        'spatial_constraints': ['existing SceneGraph planar relation schema'],
        'required_supports': ['every supported module and foot/frame/plinth component ID'],
        'surface_bindings': {'surface ID': ['component IDs']},
        'parts': [{'name': 'object ID', 'objects': ['all component IDs'],
                   'structural_features': 'existing mapped-part feature schema OR no_internal_features evidence list'}],
        'material_parameters': ['optional bounded material search declarations'],
        'lights': [{'name': 'unique name', 'type': 'AREA/POINT/SUN', 'location': 'XYZ',
                    'rotation_euler': 'XYZ radians', 'color': 'linear RGB', 'energy': 'nonnegative number'}],
        'lighting_parameters': ['nonempty bounded light/world/scene search declarations']},
}


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            result.update(chunk)
    return result.hexdigest()


def snapshot(directory):
    return {str(p.relative_to(directory)): digest(p) for p in sorted(directory.rglob('*')) if p.is_file()}


def text(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(name+' must be nonempty text')


def evidence(value, name):
    if not isinstance(value, list) or not value:
        raise ValueError(name+' requires evidence')
    for item in value:
        text(item, name)


def safe_id(value):
    if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,64}', value):
        raise ValueError('IDs must use 1..64 letters, digits, underscores or hyphens')
    return value


def unresolved_model_review(response):
    """Allow an honest review stop without pretending numeric gates passed."""
    if not response.get('needs_review', False):
        return False
    if response['needs_review'] is not True or response.get('done') is not False:
        raise ValueError('needs_review requires done=false')
    if response.get('actions') or response.get('operations'):
        raise ValueError('needs_review cannot accompany geometry edits')
    evidence(response.get('unresolved_evidence'), 'unresolved model review')
    return True


def validate_inventory(inventory):
    """Record visible objects, surface hypotheses and explicit uncertainties."""
    from photara_forge.appearance.material_priors import MATERIAL_PRESETS
    objects = inventory.get('objects')
    if not isinstance(objects, list) or not 1 <= len(objects) <= 64:
        raise ValueError('inventory needs 1..64 objects, including modeled room surfaces')
    ids, surfaces = set(), set()
    for obj in objects:
        ident = safe_id(obj['id'])
        if ident in ids:
            raise ValueError('duplicate object ID')
        ids.add(ident)
        for key in ('label', 'prompt', 'support_morphology'):
            text(obj.get(key), key)
        evidence(obj.get('evidence'), ident)
        if type(obj.get('requires_support')) is not bool:
            raise ValueError('each object must explicitly declare requires_support')
        if not isinstance(obj.get('surfaces'), list) or not obj['surfaces']:
            raise ValueError('each object requires per-surface material hypotheses')
        for surface in obj['surfaces']:
            sid = safe_id(surface['id'])
            if sid in surfaces:
                raise ValueError('surface IDs must be globally unique')
            surfaces.add(sid)
            text(surface.get('object_label'), 'surface object_label')
            if surface.get('category') not in MATERIAL_PRESETS:
                raise ValueError('unsupported material category')
            confidence = surface.get('confidence')
            if isinstance(confidence, bool) or not isinstance(confidence, (int, float)) or not 0 <= confidence <= 1:
                raise ValueError('material confidence must be a finite value in 0..1')
            evidence(surface.get('evidence'), sid)
            if not isinstance(surface.get('alternatives'), list):
                raise ValueError('material alternatives must be recorded')
    evidence(inventory.get('assumptions'), 'scene assumptions')
    return inventory


def approval(response, required):
    checks = response.get('checks', {})
    if not isinstance(checks, dict):
        raise ValueError('review checks must be an object')
    failures = []
    for name in required:
        check = checks.get(name, {})
        if check.get('passed') is not True:
            failures.append(name)
        evidence(check.get('evidence'), name)
    return dict(passed=response.get('approved') is True and not failures,
                failures=failures, checks=checks)


class AwaitingAgent(Exception):
    def __init__(self, request, response):
        self.request, self.response = str(request), str(response)


class NeedsReview(Exception):
    def __init__(self, result):
        self.result = result


class SerialWorkflow:
    def __init__(self, config_path, out_dir, *, resume=False, retry_from=None):
        self.config_path = Path(config_path).resolve()
        self.config = read(self.config_path)
        self.out = Path(out_dir).resolve()
        self.image = (self.config_path.parent/self.config['image']).resolve()
        text(self.config.get('description'), 'description')
        requirements = self.config.get('requirements', [])
        if not isinstance(requirements, list):
            raise ValueError('requirements must be a list of {id, description}')
        req_ids = set()
        for req in requirements:
            ident = safe_id(req['id'])
            text(req.get('description'), 'requirement description')
            if ident in req_ids:
                raise ValueError('duplicate requirement ID')
            req_ids.add(ident)
        self.gates = ControllerConfig(capture=False)
        tolerances = self.config.get('tolerances', {})
        if set(tolerances) - _TOLERANCES:
            raise ValueError('unsupported tolerance keys')
        for key, value in tolerances.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or value < 0:
                raise ValueError('tolerances must be nonnegative finite numbers')
            if key in {'min_view_iou', 'min_geometry_overlap'} and not 0 < value <= 1:
                raise ValueError('overlap tolerances must be in (0,1]')
            setattr(self.gates, key, value)
        command = self.config.get('agent_command')
        if command is not None and (not isinstance(command, list) or not command or
                                     not all(isinstance(v, str) and v for v in command)):
            raise ValueError('agent_command must be an argv array')
        self.command = command
        self.signature = dict(config=self.config, image_sha256=digest(self.image))
        if 'reference_bundle' in self.config:
            source = (self.config_path.parent/self.config['reference_bundle']).resolve()
            bundle = ReferenceBundle.load(source)
            assets = [source]
            for view in bundle.views:
                assets.extend((source.parent/v).resolve() for k, v in view.to_dict().items()
                              if k.endswith('_path') and v is not None)
                assets.extend((source.parent/v).resolve() for v in view.part_mask_paths.values())
            assets.extend((source.parent/v).resolve() for v in
                          [bundle.pointcloud_path, bundle.surface_mesh_path, *bundle.part_meshes.values()] if v)
            self.signature['reference_assets'] = {str(p): digest(p) for p in sorted(set(assets))}
        if retry_from is not None and (not resume or retry_from not in STAGES):
            raise ValueError('retry_from requires resume and a known stage')
        manifest = self.out/'workflow.json'
        if resume:
            self.state = read(manifest)
            if self.state['inputs'] != self.signature:
                raise ValueError('workflow inputs changed; start a new run')
            self.verify()
        else:
            if self.out.exists() and (not self.out.is_dir() or any(self.out.iterdir())):
                raise ValueError('workflow output must be new or empty; use --resume')
            (self.out/'input').mkdir(parents=True)
            shutil.copy2(self.image, self.out/'input'/('reference'+self.image.suffix))
            self.state = dict(version=1, inputs=self.signature, status='ready', stages={}, attempts=[])
            write(self.out/'config.json', self.config)
        self.input_image = self.out/'input'/('reference'+self.image.suffix)
        if digest(self.input_image) != self.signature['image_sha256']:
            raise ValueError('retained input image changed')
        if retry_from:
            for name in STAGES[STAGES.index(retry_from):]:
                previous = self.state['stages'].pop(name, None)
                if previous:
                    self.state['attempts'].append(dict(stage=name, **previous))
        self.context = {name: record['result'] for name, record in self.state['stages'].items()
                        if record['status'] == 'passed'}
        self.save()

    def save(self):
        write(self.out/'workflow.json', self.state)

    def verify(self):
        for name, record in self.state['stages'].items():
            if record['status'] == 'passed' and snapshot(Path(record['directory'])) != record['artifacts']:
                raise ValueError('checkpoint modified: '+name)

    def agent(self, directory, task, payload):
        """File handoff works in the current chat; command mode runs unattended."""
        directory.mkdir(parents=True, exist_ok=True)
        request, response = directory/'request.json', directory/'response.json'
        packet = dict(protocol='photara-workflow-v1', task=task,
                      description=self.config['description'], requirements=self.config.get('requirements', []),
                      tolerances=asdict(self.gates), image=str(self.input_image),
                      response_contract=_RESPONSE_CONTRACTS.get(task, {
                          'approved': 'boolean', 'checks': {'each requested check': {
                              'passed': 'boolean', 'evidence': ['observations supporting this check']}}}),
                      **payload)
        if request.exists() and read(request) != packet:
            raise ValueError('agent request changed; retry the stage in a new attempt')
        if not request.exists():
            write(request, packet)
        if not response.exists() and self.command:
            process = subprocess.run([*self.command, str(request), str(response)],
                capture_output=True, text=True, timeout=self.config.get('agent_timeout', 300))
            (directory/'backend.log').write_text(process.stdout+'\n'+process.stderr, encoding='utf-8')
            if process.returncode:
                raise RuntimeError('agent command failed: '+str(directory/'backend.log'))
        if not response.exists():
            raise AwaitingAgent(request, response)
        result = read(response)
        if not isinstance(result, dict):
            raise ValueError('agent response must be a JSON object')
        return result

    def cached(self, directory, action):
        receipt = directory/'completed.json'
        if receipt.exists():
            saved = read(receipt)
            actual = snapshot(directory)
            actual.pop('completed.json', None)
            if actual != saved['artifacts']:
                raise ValueError('substage checkpoint modified: '+str(directory))
            return saved['result']
        result = action()
        write(receipt, dict(result=result, artifacts=snapshot(directory)))
        return result

    def run(self):
        for name in STAGES:
            previous = self.state['stages'].get(name)
            if previous and previous['status'] == 'passed':
                continue
            if previous and previous['status'] == 'awaiting_agent':
                directory = Path(previous['directory'])
            else:
                if previous:
                    self.state['attempts'].append(dict(stage=name, **previous))
                count = sum(a['stage'] == name for a in self.state['attempts'])
                directory = self.out/name/f'attempt_{count:03d}'
                directory.mkdir(parents=True, exist_ok=False)
            record = dict(status='running', directory=str(directory))
            self.state['stages'][name] = record
            self.state.update(status='running', current_stage=name)
            self.save()
            try:
                result = getattr(self, 'stage_'+name)(directory)
                if result.get('status') != 'passed':
                    raise NeedsReview(result)
            except AwaitingAgent as exc:
                record.update(status='awaiting_agent', request=exc.request, response=exc.response)
            except NeedsReview as exc:
                record.update(status='needs_review', result=exc.result)
            except Exception as exc:
                record.update(status='failed', error=f'{type(exc).__name__}: {exc}')
            else:
                record.update(status='passed', result=result, artifacts=snapshot(directory))
                self.context[name] = result
            self.state['status'] = record['status']
            self.save()
            if record['status'] != 'passed':
                return self.summary()
        self.state.update(status='passed', current_stage='acceptance')
        self.save()
        return self.summary()

    def summary(self):
        result = dict(status=self.state['status'], current_stage=self.state.get('current_stage'),
                      manifest=str(self.out/'workflow.json'),
                      stage=self.state['stages'].get(self.state.get('current_stage'), {}),
                      scope='Configured observations, explicit inventory, declared supports and agent reviews; hidden geometry and physical stability are not certified.')
        write(self.out/'result.json', result)
        return result

    def stage_interpretation(self, out):
        response = self.agent(out/'agent', 'interpret_scene', dict(
            instructions='Identify each modeled object including room surfaces, per-surface materials, support morphology, evidence and alternatives. Return inventory; do not infer material confidence from SAM scores.'))
        inventory = validate_inventory(response['inventory'])
        write(out/'inventory.json', inventory)
        return dict(status='passed', inventory=inventory)

    def stage_perception(self, out):
        if 'reference_bundle' in self.config:
            source = (self.config_path.parent/self.config['reference_bundle']).resolve()
            bundle = ReferenceBundle.load(source)
            required = {o['id'] for o in self.context['interpretation']['inventory']['objects']}
            target = out/'reference'
            target.mkdir(parents=True, exist_ok=True)
            def retain(value):
                if value is None:
                    return None
                path = (source.parent/value).resolve()
                name = 'assets/'+digest(path)+path.suffix
                destination = target/name
                destination.parent.mkdir(exist_ok=True)
                if not destination.exists():
                    shutil.copy2(path, destination)
                return name
            for view in bundle.views:
                if not required.issubset(view.part_mask_paths):
                    raise ValueError('prepared reference missing inventory masks')
                for key in ('rgb_path', 'mask_path', 'depth_path', 'normal_path',
                            'confidence_path', 'points_camera_path', 'geometry_valid_path', 'occluder_depth_path'):
                    setattr(view, key, retain(getattr(view, key)))
                view.part_mask_paths = {k: retain(v) for k, v in view.part_mask_paths.items()}
            bundle.pointcloud_path = retain(bundle.pointcloud_path)
            bundle.surface_mesh_path = retain(bundle.surface_mesh_path)
            bundle.part_meshes = {k: retain(v) for k, v in bundle.part_meshes.items()}
            bundle.load_data(target)  # Validate sizes and asset readability before passing.
            bundle.text_spec = dict(description=self.config['description'], requirements=self.config.get('requirements', []))
            bundle.save(target/'bundle.json')
            return dict(status='passed', bundle=str(target/'bundle.json'), source=str(source),
                        source_sha256=digest(source), prepared_reference=True)
        from photara_forge.reference.photo import prepare_photo_reference
        inventory = self.context['interpretation']['inventory']
        options = copy.deepcopy(self.config['perception'])
        options.setdefault('target_mode', 'part_union')
        for key in ('sam_checkpoint', 'moge_checkpoint', 'inference_python'):
            if key in options and (self.config_path.parent/options[key]).exists():
                options[key] = str((self.config_path.parent/options[key]).resolve())
        if set(options).intersection({'image_path', 'out_dir', 'part_prompts'}):
            raise ValueError('perception input/output and part prompts are controlled by the workflow')
        result = prepare_photo_reference(self.input_image, out/'reference',
            part_prompts={o['id']: o['prompt'] for o in inventory['objects']}, **options)
        bundle = ReferenceBundle.load(result['bundle'])
        bundle.text_spec = dict(description=self.config['description'], requirements=self.config.get('requirements', []))
        bundle.save(result['bundle'])
        return dict(status='passed', **result)

    def stage_perception_review(self, out):
        response = self.agent(out/'agent', 'review_perception', dict(
            inventory=self.context['interpretation']['inventory'], perception=self.context['perception'],
            instructions='Open original image, selected masks and perception.json. Check every instance and the camera/scale/world-frame hypotheses. Return approved and checks with passed/evidence.'))
        required = ['mask:'+o['id'] for o in self.context['interpretation']['inventory']['objects']]
        result = approval(response, required+['camera_scale_frame'])
        return dict(status='passed' if result['passed'] else 'needs_review', **result)

    def object_reference(self, obj, out):
        source = Path(self.context['perception']['bundle'])
        bundle = ReferenceBundle.load(source)
        data = bundle.to_dict()
        for view in data['views']:
            paths = view['part_mask_paths']
            view['mask_path'] = paths[obj['id']]
            view['part_mask_paths'] = {}
            if self.config.get('object_observed_occlusion', False):
                # Other observed surfaces may occlude an otherwise complete
                # component. Keep the target mask unchanged; only composite
                # measured/predicted foreground depth outside that mask.
                from PIL import Image
                target_mask = np.asarray(Image.open(source.parent/view['mask_path']).convert('L')) > 0
                depth = np.load(source.parent/view['depth_path']).copy()
                # A small uncertainty margin prevents noisy coplanar depth
                # (e.g. the floor next to a rug) acting as an artificial crop.
                depth += .05
                depth[target_mask] = np.inf
                depth[~np.isfinite(depth) | (depth <= 0)] = np.inf
                occluder_path = out/(view['camera']['name']+'_observed_occluder.npy')
                np.save(occluder_path, depth)
                view['occluder_depth_path'] = str(occluder_path.resolve())
            for key, value in list(view.items()):
                if key.endswith('_path') and value is not None:
                    view[key] = str((source.parent/value).resolve())
        data['pointcloud_path'] = data['surface_mesh_path'] = None
        data['text_spec']['object'] = obj
        target = out/'bundle.json'
        write(target, data)
        return target

    def model_object(self, obj, out):
        from photara_forge.agent.visual_loop import observation
        from photara_forge.agent.local_search import search_actions
        from photara_forge.agent.construction import apply_modeling_operations, _check_part
        from photara_forge.evaluator.report import score_report
        from photara_forge.experiments import _validate_parameterized_scene, _validate_scene_reference_frame
        out.mkdir(parents=True, exist_ok=True)
        reference_path = self.object_reference(obj, out)
        bundle = ReferenceBundle.load(reference_path)
        reference = bundle.load_data(reference_path.parent)
        response = self.agent(out/'initial', 'model_object', dict(object=obj,
            reference=str(reference_path), modeling_skill=modeling_context(),
            instructions='Return scene: a parameterized SceneGraph in the reference world frame, with globally unique part IDs, separate material surfaces, bounded editing policies and internal assembly constraints. Include coarse placement; no imported meshes or generated code.'))
        scene = SceneGraph.from_dict(response['scene'])
        if not 1 <= len(scene.parts) <= 128:
            raise ValueError('object scene must contain 1..128 parameterized parts')
        for part in scene.parts.values():
            _check_part(part)
        _validate_parameterized_scene(scene)
        _validate_scene_reference_frame(scene, bundle)
        rounds = self.config.get('model_rounds', 6)
        if type(rounds) is not int or not 1 <= rounds <= 32:
            raise ValueError('model_rounds must be in 1..32')
        controller = GeometryAgentController(scene, reference, run_dir=out/'validation', config=self.gates)
        history = []
        cameras = None
        for index in range(rounds):
            directory = out/f'round_{index:03d}'
            directory.mkdir(exist_ok=True)
            outcome = controller._evaluate(scene)
            before = outcome.report
            gate = controller._acceptance(scene, before)
            scene.save(directory/'scene.json')
            before.save(directory/'report.json')
            images_path = directory/'images.json'
            if images_path.exists():
                images = read(images_path)
                from photara_forge.reference.camera import Camera
                cameras = {i['view']: Camera.from_dict(i['camera']) for i in images if i['kind'] == 'inspection'}
            else:
                images, cameras = observation(scene, reference, directory/'views', cameras,
                    self.config.get('inspection_resolution', 192))
                write(images_path, images)
            response = self.agent(directory/'agent', 'refine_object', dict(object=obj,
                text_spec=bundle.text_spec, scene=scene.to_dict(), metrics=before.to_dict(),
                acceptance=gate, images=images, history=history, modeling_skill=modeling_context(),
                instructions='Inspect every supplied image. Return diagnosis, done and bounded actions OR an atomic operations plan with rationale/evidence. A done response must contain no edits; hidden views are plausibility checks only.'))
            text(response.get('diagnosis'), 'diagnosis')
            if type(response.get('done')) is not bool:
                raise ValueError('done must be a boolean')
            if unresolved_model_review(response):
                scene.save(out/'final_scene.json')
                return dict(status='needs_review', reason='agent_review_unresolved',
                            scene=str(out/'final_scene.json'), acceptance=gate,
                            diagnosis=response['diagnosis'],
                            evidence=response['unresolved_evidence'], history=history)
            if response['done']:
                if response.get('actions') or response.get('operations'):
                    raise ValueError('done cannot accompany edits')
                scene.save(out/'final_scene.json')
                return dict(status='passed' if gate['passed'] else 'needs_review',
                            scene=str(out/'final_scene.json'), acceptance=gate, history=history)
            if response.get('operations') is not None:
                if response.get('actions'):
                    raise ValueError('choose operations or actions')
                plan = response.get('plan', {})
                text(plan.get('rationale'), 'plan rationale')
                evidence(plan.get('evidence'), 'modeling plan')
                if plan.get('stage') not in {'proportions', 'parts_and_connections', 'detail'}:
                    raise ValueError('modeling plan requires a supported stage')
                candidate = apply_modeling_operations(scene, response['operations'])
                evaluated = controller._evaluate(candidate)
                eligible, reason = controller._judge(before, evaluated.report,
                    controller._hard_violations(candidate, evaluated.report),
                    score_report(before), score_report(evaluated.report))
                winner = candidate if eligible else None
                receipt = dict(eligible=eligible, reason=reason, plan=plan)
            else:
                selected, receipt = search_actions(scene, response.get('actions'), controller, before,
                    budget=self.config.get('search_budget', 5))
                winner = selected['scene'] if selected else None
            if winner is not None:
                # Verify serialized geometry before committing a candidate.
                winner.save(directory/'candidate.json')
                winner = SceneGraph.load(directory/'candidate.json')
                check = controller._evaluate(winner).report
                valid, reason = controller._judge(before, check, controller._hard_violations(winner, check),
                                                  score_report(before), score_report(check))
                if not valid:
                    raise ValueError('candidate failed serialized replay: '+reason)
                scene = winner
            history.append(dict(round=index, accepted=winner is not None,
                                diagnosis=response['diagnosis'], search=receipt))
            write(directory/'decision.json', history[-1])
        scene.save(out/'final_scene.json')
        return dict(status='needs_review', reason='model_round_budget_without_final_review',
                    scene=str(out/'final_scene.json'), history=history)

    def stage_components(self, out):
        objects = {}
        for obj in self.context['interpretation']['inventory']['objects']:
            result = self.cached(out/obj['id'], lambda obj=obj: self.model_object(obj, out/obj['id']))
            objects[obj['id']] = result
            if result['status'] != 'passed':
                return dict(status='needs_review', objects=objects, failed_object=obj['id'])
        return dict(status='passed', objects=objects)

    def stage_assembly(self, out):
        response = self.agent(out/'agent', 'assemble_scene', dict(
            inventory=self.context['interpretation']['inventory'], components=self.context['components'],
            reference=self.context['perception']['bundle'],
            instructions='Return groups (one per inventory object, parts and delta bounds), spatial_constraints, required_supports, surface_bindings, parts mappings with structural_features or explicit no_internal_features evidence, material_parameters, lighting_parameters. Include room/floor/wall contracts and every module-to-support link. Never modify component geometry.'))
        scene = SceneGraph(scene_id='workflow_scene', parts={})
        object_parts = {}
        inherited_supports = set()
        for ident, result in self.context['components']['objects'].items():
            component = SceneGraph.load(result['scene'])
            object_parts[ident] = list(component.parts)
            for part in component.parts.values():
                scene.add_part(part.clone())
            scene.spatial_constraints.extend(component.spatial_constraints)
            inherited_supports.update(component.metadata.get('required_supports', []))
        groups = response['groups']
        if len(groups) != len(object_parts) or {g['id'] for g in groups} != set(object_parts):
            raise ValueError('one layout assembly is required for every inventory object')
        for group in groups:
            if set(group['parts']) != set(object_parts[group['id']]):
                raise ValueError('layout group must preserve complete component assembly')
        scene.spatial_constraints.extend(response['spatial_constraints'])
        required = response['required_supports']
        if not isinstance(required, list) or len(set(required)) != len(required) or set(required)-set(scene.parts):
            raise ValueError('required_supports must be unique modeled part IDs')
        if not inherited_supports.issubset(required):
            raise ValueError('assembly cannot omit component-declared required supports')
        from photara_forge.scene.spatial import audit_scene_spatial
        from photara_forge.scene.geometry import build_scene_meshes
        # Check declaration coverage here; actual contacts are repaired by layout.
        scene.metadata['required_supports'] = required
        scene.metadata['support_exemptions'] = {pid: [obj['support_morphology']] for obj in self.context['interpretation']['inventory']['objects'] if not obj['requires_support'] for pid in object_parts[obj['id']]}
        support = audit_scene_spatial(scene, build_scene_meshes(scene))
        if support.get('support_coverage', {}).get('status') != 'passed':
            raise ValueError('support declaration coverage is incomplete')
        priors, bound = [], []
        for obj in self.context['interpretation']['inventory']['objects']:
            if obj['requires_support'] and not set(required).intersection(object_parts[obj['id']]):
                raise ValueError('support-requiring object omitted from required_supports: '+obj['id'])
            for surface in obj['surfaces']:
                names = response['surface_bindings'][surface['id']]
                if not names or set(names)-set(object_parts[obj['id']]):
                    raise ValueError('material bindings must target their own modeled object')
                bound.extend(names)
                priors.append(dict(surface, part_id=obj['id'], objects=names, source='agent_visual_assessment'))
        if len(set(bound)) != len(bound) or set(bound) != set(scene.parts):
            raise ValueError('every modeled surface must have exactly one material hypothesis')
        from photara_forge.appearance.material_priors import normalize_material_priors
        textures=response.get('surface_textures', {})
        if set(textures)-{p['id'] for p in priors}:
            raise ValueError('surface texture must bind an inventoried material hypothesis')
        for prior in priors:
            if prior['id'] in textures:
                texture_spec=textures[prior['id']]
                source=Path(texture_spec['path'] if isinstance(texture_spec,dict) else texture_spec).resolve()
                mapping=texture_spec.get('mapping','object_spherical') if isinstance(texture_spec,dict) else 'object_spherical'
                if source.suffix.lower() not in {'.png','.jpg','.jpeg'} or not source.is_file():
                    raise ValueError('surface texture must be an existing raster asset')
                target=out/'textures'/(digest(source)+source.suffix);target.parent.mkdir(exist_ok=True);shutil.copy2(source,target)
                prior.update(base_color_texture=str(target),texture_mapping=mapping)
        normalize_material_priors(priors)  # Validate now; initialize from raw hypotheses later.
        bundle_path = Path(self.context['perception']['bundle'])
        bundle = ReferenceBundle.load(bundle_path)
        view = bundle.views[0]
        mappings = response['parts']
        if {p['name'] for p in mappings} != set(object_parts) or len(mappings) != len(object_parts):
            raise ValueError('one Blender part mapping is required per inventory object')
        for part in mappings:
            if set(part['objects']) != set(object_parts[part['name']]):
                raise ValueError('part mapping must cover the entire component')
            part['reference_mask'] = str((bundle_path.parent/view.part_mask_paths[part['name']]).resolve())
            part['min_geometry_iou'] = self.gates.min_view_iou
            if not part.get('structural_features'):
                evidence(part.get('no_internal_features'), 'internal feature applicability')
        scene.save(out/'scene.json')
        config = dict(reference=str((bundle_path.parent/view.rgb_path).resolve()), parts=mappings,
                      spatial_constraints=scene.spatial_constraints, required_supports=required, support_exemptions=scene.metadata['support_exemptions'])
        write(out/'bindings.json', dict(config=config, priors=priors))
        return dict(status='passed', scene=str(out/'scene.json'), groups=groups, config=config,
                    priors=priors, material_parameters=response.get('material_parameters', []),
                    lighting_parameters=response['lighting_parameters'], lights=response.get('lights', []))

    def stage_layout(self, out):
        from photara_forge.agent.assembly_layout import optimize_assemblies
        source = self.context['assembly']
        path = Path(self.context['perception']['bundle'])
        bundle = ReferenceBundle.load(path)
        return optimize_assemblies(SceneGraph.load(source['scene']), bundle.load_data(path.parent),
            source['groups'], out/'search', config=self.gates, **self.config.get('layout', {}))

    def part_gate(self, report):
        failures = []
        spatial = report.get('spatial', {})
        if spatial.get('status') != 'passed' or spatial.get('support_coverage', {}).get('status') != 'passed':
            failures.append('evaluated_blender_spatial_and_support_coverage')
        for part in report['parts']:
            iou = part['geometry']['silhouette']['iou']
            if not np.isfinite(iou) or iou < self.gates.min_view_iou or part['geometry'].get('status') == 'failed':
                failures.append('part_geometry:'+part['name'])
        return failures

    def stage_geometry(self, out):
        from photara_forge.blender_backend.exporter import export_for_blender
        from photara_forge.appearance.parts import run_part_evaluation
        from photara_forge.agent.visual_loop import observation
        path = Path(self.context['perception']['bundle'])
        bundle = ReferenceBundle.load(path)
        data = bundle.load_data(path.parent)
        scene = SceneGraph.load(self.context['layout']['scene'])
        native = out/'native'
        def build():
            from photara_forge.blender_backend.workflow_scene import prepare_workflow_scene
            from photara_forge.scene.spatial import resolve_scene_spatial_constraints
            manifest = export_for_blender(scene, {n: v.camera for n, v in data.items()},
                native/'export', blender_bin=self.config.get('blender'), run_blender=True)
            if manifest.get('execution', {}).get('status') == 'failed':
                raise RuntimeError('Blender export failed; inspect '+str(native/'export/blender.log'))
            prepared = prepare_workflow_scene(Path(manifest['output_dir'])/'scene.blend',
                native/'prepared', lights=self.context['assembly']['lights'], blender=self.config.get('blender'))
            blend = prepared['blend']
            config = dict(self.context['assembly']['config'], blend=blend,
                          spatial_constraints=resolve_scene_spatial_constraints(scene))
            write(native/'evaluation.json', config)
            report = run_part_evaluation(native/'evaluation.json', native/'evaluation', blender=self.config.get('blender'))
            images, _ = observation(scene, data, native/'inspection', resolution=self.config.get('inspection_resolution', 192))
            return dict(blend=blend, report=report, config=config, images=images, top=prepared['top'],
                        receipt=str(native/'evaluation/receipt.json'))
        result = self.cached(native, build)
        failures = self.part_gate(result['report'])
        if failures:
            return dict(status='needs_review', failures=failures, **result)
        required = ['solid_thickness', 'shared_assembly_planes', 'support_morphology',
                    'support_inventory_complete', 'room_contacts_top_view', 'internal_structure']
        response = self.agent(out/'agent', 'review_geometry', dict(**result,
            scene=self.context['layout']['scene'], inventory=self.context['interpretation']['inventory'],
            required_checks=required,
            instructions='Inspect actual Blender evaluated world_geometry in the receipt, renders and top view. Return approved and checks with passed/evidence for all required_checks. Passing declared support coverage does not prove the inventory is complete.'))
        review = approval(response, required)
        return dict(status='passed' if review['passed'] else 'needs_review', review=review, **result)

    def stage_materials(self, out):
        return self.appearance(out, lighting=False)

    def stage_lighting(self, out):
        return self.appearance(out, lighting=True)

    def appearance(self, out, *, lighting):
        from photara_forge.appearance.optimize import run_appearance
        assembly = self.context['assembly']
        parameters = assembly['lighting_parameters' if lighting else 'material_parameters']
        allowed = {'light', 'world', 'scene'} if lighting else {'material'}
        if any(p.get('kind') not in allowed for p in parameters):
            raise ValueError('material and lighting stages must use separate parameter kinds')
        if lighting and not parameters:
            raise ValueError('lighting stage requires explicit bounded lighting candidates')
        blend = self.context['materials']['blend'] if lighting else self.context['geometry']['blend']
        settings = self.config.get('appearance', {})
        if set(settings) - {'rounds', 'samples', 'max_candidates', 'min_improvement', 'max_region_regression'}:
            raise ValueError('appearance settings cannot override bindings, priors or geometry contracts')
        config = dict(self.context['geometry']['config'], **settings, blend=blend, parameters=parameters)
        if lighting:
            config.pop('material_priors', None)
            config.pop('material_assessments', None)
        else:
            config['material_priors'] = assembly['priors']
        write(out/'config.json', config)
        result = run_appearance(out/'config.json', out/'search', blender=self.config.get('blender'))
        if result.get('status') not in {'improved', 'unchanged'}:
            raise ValueError('appearance search did not produce a valid outcome')
        # improved/unchanged are search outcomes, not overall acceptance.
        return dict(status='passed', search_status=result['status'], result=result,
                    blend=str(out/'search/final.blend'), render=str(out/'search/final.png'))

    def stage_acceptance(self, out):
        from photara_forge.appearance.parts import run_part_evaluation
        config = dict(self.context['geometry']['config'], blend=self.context['lighting']['blend'])
        write(out/'evaluation.json', config)
        report = self.cached(out/'evaluation', lambda: run_part_evaluation(
            out/'evaluation.json', out/'evaluation', blender=self.config.get('blender')))
        failures = self.part_gate(report)
        if failures:
            return dict(status='needs_review', failures=failures, report=report)
        required = ['whole_scene_likeness', 'materials', 'lighting', 'geometry_preserved']
        required += ['requirement:'+r['id'] for r in self.config.get('requirements', [])]
        response = self.agent(out/'agent', 'review_final_scene', dict(
            blend=self.context['lighting']['blend'], render=self.context['lighting']['render'],
            report=report, geometry=self.context['geometry'], materials=self.context['materials'],
            lighting=self.context['lighting'], required_checks=required,
            instructions='Inspect reference and final renders, fixed-geometry receipts and every textual requirement. Return approved and checks with passed/evidence. Report failed or unknown checks honestly.'))
        review = approval(response, required)
        return dict(status='passed' if review['passed'] else 'needs_review',
                    blend=self.context['lighting']['blend'], render=self.context['lighting']['render'],
                    review=review, report=report)


def run_workflow(config_path, out_dir, *, resume=False, retry_from=None):
    return SerialWorkflow(config_path, out_dir, resume=resume, retry_from=retry_from).run()
