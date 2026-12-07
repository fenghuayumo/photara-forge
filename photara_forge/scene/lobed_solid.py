"""Closed parameterized radial solids with shallow lobes and axial dimples."""
import numpy as np
import trimesh


def build_lobed_solid(parameters):
    radius = float(parameters['radius'])
    height = float(parameters['height'])
    exponent = float(parameters.get('exponent', .85))
    taper = float(parameters.get('taper', .07))
    lobe_depth = float(parameters.get('lobe_depth', .025))
    lobes = int(parameters.get('lobes', 5))
    phase = np.deg2rad(float(parameters.get('phase_degrees', 0)))
    top = float(parameters.get('top_dimple', .06*height))
    bottom = float(parameters.get('bottom_dimple', .035*height))
    ellipticity = float(parameters.get('ellipticity', 0))
    sections = int(parameters.get('sections', 96))
    rings = int(parameters.get('rings', 64))
    values = [radius,height,exponent,taper,lobe_depth,phase,top,bottom,ellipticity]
    if not np.isfinite(values).all() or radius <= 0 or height <= 0:
        raise ValueError('radial solid requires finite values and positive dimensions')
    if not (.5 <= exponent <= 1.5 and abs(taper) <= .25 and 0 <= lobe_depth <= .12
            and 2 <= lobes <= 8 and abs(ellipticity) <= .2 and 0 <= top <= height*.2
            and 0 <= bottom <= height*.2 and 12 <= sections <= 128 and 8 <= rings <= 128):
        raise ValueError('radial solid parameter exceeds bounded shape catalog')
    theta = np.linspace(0,np.pi,rings+1)[1:-1,None]
    phi = np.linspace(0,2*np.pi,sections,endpoint=False)[None,:]
    c,s = np.cos(theta),np.sin(theta)
    # Top shoulders are wider; lobes strengthen at the shoulders and calyx.
    rho = radius*s**exponent*(1+taper*c)
    rho = rho*(1+lobe_depth*(.35+.65*c*c)*np.cos(lobes*phi+phase)
               +ellipticity*np.cos(2*phi+phase))
    z = np.broadcast_to(height*.5*c,(rings-1,sections)).copy()
    z -= top*np.exp(-(theta/.29)**2)
    z += bottom*np.exp(-((np.pi-theta)/.26)**2)
    z += height*lobe_depth*.25*np.cos(lobes*phi+phase)*s*np.abs(c)**3
    xyz = np.stack([rho*np.cos(phi),rho*np.sin(phi),z],axis=-1).reshape(-1,3)
    verts = np.vstack([[0,0,height/2-top],xyz,[0,0,-height/2+bottom]])
    faces=[]
    for j in range(sections): faces.append([0,1+j,1+(j+1)%sections])
    for i in range(rings-2):
        for j in range(sections):
            a=1+i*sections+j; b=1+i*sections+(j+1)%sections
            faces.extend([[a,a+sections,b],[b,a+sections,b+sections]])
    end=len(verts)-1; start=1+(rings-2)*sections
    for j in range(sections): faces.append([end,start+(j+1)%sections,start+j])
    mesh=trimesh.Trimesh(vertices=verts,faces=faces,process=False)
    mesh.fix_normals()
    return mesh
