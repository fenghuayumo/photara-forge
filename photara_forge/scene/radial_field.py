"""Replayable closed radial surfaces with measured, nonperiodic relief.

Radii are samples on latitude rings, not a procedural noise texture.  Positive
radii preserve a star-shaped solid; the caller retains fitting provenance.
"""
import numpy as np
import trimesh


def build_radial_field_solid(parameters):
    radius=float(parameters['radius'])
    field=np.asarray(parameters['radii'],dtype=float)
    strength=float(parameters.get('relief_strength',1.))
    poles=np.asarray(parameters.get('pole_radii',[1.,1.]),dtype=float)
    if not np.isfinite(radius) or radius<=0 or field.ndim!=2 or not (8<=field.shape[0]<=256 and 16<=field.shape[1]<=512):
        raise ValueError('radial field requires positive radius and 8..256 by 16..512 samples')
    if not np.isfinite(field).all() or np.any(field<.35) or np.any(field>1.8) or poles.shape!=(2,) or not np.isfinite(poles).all() or np.any(poles<.35) or np.any(poles>1.8):
        raise ValueError('radial samples must be finite in .35..1.8')
    if not np.isfinite(strength) or not 0<=strength<=1:
        raise ValueError('relief strength must be in 0..1')
    n,m=field.shape
    theta=np.arange(1,n+1)[:,None]*np.pi/(n+1);phi=np.arange(m)[None,:]*2*np.pi/m
    directions=np.stack(np.broadcast_arrays(np.sin(theta)*np.cos(phi),np.sin(theta)*np.sin(phi),np.cos(theta)),axis=-1)
    # Strength scales detail around each ring's mean, preserving gross shape.
    radial=field.mean(1,keepdims=True)+strength*(field-field.mean(1,keepdims=True))
    vertices=np.vstack(([0,0,radius*poles[0]],(radius*radial[...,None]*directions).reshape(-1,3),[0,0,-radius*poles[1]]))
    faces=[]
    for j in range(m):faces.append([0,1+j,1+(j+1)%m])
    for i in range(n-1):
        for j in range(m):
            a=1+i*m+j;b=1+i*m+(j+1)%m;faces.extend([[a,a+m,b],[b,a+m,b+m]])
    end=len(vertices)-1;start=1+(n-1)*m
    for j in range(m):faces.append([end,start+(j+1)%m,start+j])
    mesh=trimesh.Trimesh(vertices=vertices,faces=faces,process=False);mesh.fix_normals()
    return mesh
