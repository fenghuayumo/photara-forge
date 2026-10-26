"""Rigid upright placement against an explicitly supplied wall and floor."""
from __future__ import annotations
import numpy as np
import trimesh

def _unit(value):
    a=np.asarray(value,dtype=float)
    if a.shape!=(3,) or not np.isfinite(a).all() or np.linalg.norm(a)<1e-12:
        raise ValueError('placement directions must be finite nonzero XYZ vectors')
    return a/np.linalg.norm(a)

def place_against_wall(vertices, *, back_normal, up, wall_outward_normal,
                       wall_point, floor_point, clearance=.005, scale=1.,
                       tangent_offset=0.):
    """Return a uniform-scale/rigid transform with exact declared contacts.

    The wall's outward normal points from the room into the wall; the source
    back normal points out of its rear face. The supplied wall must be upright.
    No wall, floor, units or physical relation is inferred from image pixels.
    """
    v=np.asarray(vertices,dtype=float)
    if v.ndim!=2 or v.shape[1]!=3 or not len(v) or not np.isfinite(v).all():
        raise ValueError('placement requires finite Nx3 vertices')
    z,n,a=_unit(up),_unit(wall_outward_normal),_unit(back_normal)
    if abs(z@n)>1e-6 or abs(z@a)>1e-6:
        raise ValueError('wall and source rear face must be perpendicular to the upright axis')
    if (not np.isfinite([clearance,scale,tangent_offset]).all()
            or clearance<0 or scale<=0):
        raise ValueError('invalid placement scale, clearance or tangent offset')
    wp,fp=np.asarray(wall_point,float),np.asarray(floor_point,float)
    if wp.shape!=(3,) or fp.shape!=(3,) or not np.isfinite([wp,fp]).all():
        raise ValueError('wall and floor anchors must be finite XYZ vectors')
    angle=float(np.arctan2(z@np.cross(a,n),np.clip(a@n,-1,1)))
    rotation=trimesh.transformations.rotation_matrix(angle,z)[:3,:3]
    center=v.mean(0);linear=rotation*scale
    matrix=np.eye(4);matrix[:3,:3]=linear;matrix[:3,3]=center-linear@center
    placed=v@linear.T+matrix[:3,3]
    shift=n*((n@wp)-clearance-float((placed@n).max()))
    shift+=z*((z@fp)-float((placed@z).min()))
    shift+=_unit(np.cross(z,n))*tangent_offset
    matrix[:3,3]+=shift
    return matrix
