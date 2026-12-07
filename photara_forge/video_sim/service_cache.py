"""Read the recorded tabletop service experiment's rigid, cloth and water tracks."""

from pathlib import Path

import numpy as np


class ServiceCache:
    def __init__(self, path):
        self.path = Path(path).resolve()
        with np.load(self.path, allow_pickle=False) as source:
            self.frames = len(source['head_stamp_ns'])
            self.fps = int(source.get('fps', source.get('simulation_output_fps', 30)))
            if self.frames < 2 or self.fps <= 0:
                raise ValueError('Invalid service cache timeline')
            self.link_names = source['link_names'].tolist()
            self.body_names = source['body_names'].tolist()
            self.links = source['T_scene_link']
            self.bodies = source['T_scene_body']
            self.body_deltas = source['body_world_delta_from_authored']
            self.visuals = dict(zip(source['visual_mesh_names'].tolist(), source['visual_owners'].tolist()))
            self.reference = dict(zip(source['visual_reference_names'].tolist(), source['visual_reference_matrix']))
            self.per_frame_visuals = bool(source.get('use_per_frame_visual_transforms', False))
            self.calibration = {}
            if 'asset_scales' in source and not self.per_frame_visuals:
                for name, initial, scale, centre in zip(self.body_names[:self.body_deltas.shape[1]],
                        source['authored_initial'], source['asset_scales'], source['asset_centres']):
                    authored = initial.copy()
                    u, _, vt = np.linalg.svd(authored[:3, :3])
                    authored[:3, :3] = u @ vt
                    local = np.diag([*scale, 1.])
                    local[:3, 3] = -centre * scale
                    self.calibration[name] = local @ np.linalg.inv(authored)
            self.table = source['T_scene_table']
            self.towel_frames = source['towel_vertices']
            self.towel_times = self._indices(source['towel_head_index'], len(self.towel_frames))
            self.towel_rest = source['towel_rest_vertices']
            self.towel_faces = source['towel_faces']
            self.water_frames = source['water_xyz']
            self.water_times = self._indices(source['water_head_index'], len(self.water_frames))
            self.water_phase = source['water_phase']
            self.water_radius = float(source['water_radius_m'])
            self.absorption = source['water_absorbed_head_index']
            self.recorded_acceptance = (bool(source['accepted_end_to_end'])
                                        if 'accepted_end_to_end' in source else None)
        self.link_indices = {f'G1::{name}': i for i, name in enumerate(self.link_names)}
        self.body_indices = {name: i for i, name in enumerate(self.body_names)}
        self.vessels = {phase: self.body_indices[name] for phase, name in ((0, 'Pitcher_Body'), (1, 'Cup'))}
        if (self.links.shape != (self.frames, len(self.link_names), 4, 4)
                or self.bodies.shape != (self.frames, len(self.body_names), 4, 4)
                or self.body_deltas.shape[0] != self.frames
                or self.water_frames.ndim != 3 or self.water_frames.shape[-1] != 3
                or self.water_phase.shape != self.water_frames.shape[:2]
                or self.absorption.shape != (self.water_frames.shape[1],)
                or self.towel_frames.shape[1:] != self.towel_rest.shape
                or not np.isfinite(self.water_radius) or self.water_radius <= 0):
            raise ValueError('Inconsistent service cache tracks')

    def _indices(self, indices, samples):
        if (indices.shape != (samples,) or not samples or not np.issubdtype(indices.dtype, np.integer)
                or indices[0] < 0 or indices[-1] >= self.frames or np.any(np.diff(indices) <= 0)):
            raise ValueError('Cache track requires increasing zero-based frame indices inside its timeline')
        return indices

    def transform(self, owner, index):
        if owner in self.link_indices:
            return self.links[index, self.link_indices[owner]]
        body_index = self.body_indices[owner]
        track = self.bodies if owner in self.calibration else self.body_deltas
        return track[index, body_index]

    def towel_at(self, index):
        sample = self.towel_times.searchsorted(index, side='right') - 1
        return self.towel_frames[sample] if sample >= 0 else self.towel_rest

    def water_at(self, index):
        sample = max(0, self.water_times.searchsorted(index, side='right') - 1)
        source_index = int(self.water_times[sample])
        points = self.water_frames[sample].copy()
        if index != source_index:
            for phase, body in self.vessels.items():
                mask = self.water_phase[sample] == phase
                transform = self.bodies[index, body] @ np.linalg.inv(self.bodies[source_index, body])
                points[mask] = points[mask] @ transform[:3, :3].T + transform[:3, 3]
        return points, self.absorption > index

    def summary(self):
        return {
            'cache': str(self.path), 'frames': self.frames, 'fps': self.fps,
            'pour_sample_frames_1based': (self.water_times[[0, -1]] + 1).tolist(),
            'towel_sample_frames_1based': (self.towel_times[[0, -1]] + 1).tolist(),
            'water_particles': self.water_frames.shape[1],
            'particles_with_recorded_uptake': int(np.count_nonzero(self.absorption < self.frames)),
            'recorded_end_to_end_acceptance': self.recorded_acceptance,
        }
