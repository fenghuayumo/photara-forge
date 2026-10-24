import os
import json
from pathlib import Path
import numpy as np
import cv2
from scipy.optimize import least_squares
from photara_forge.reference.camera import Camera

out=Path(os.environ.get('PHOTARA_SCENE_OUT', 'outputs/studio1_scene')).resolve()
out.mkdir(parents=True,exist_ok=True)
# Measured photo landmarks: top front-left/front-right/rear-right and cabinet feet.
uv=np.array([[247,417],[704,488],[981,352],[260,603],[699,712],[968,510]],float)
# x across front, y along right side; assume 2.4m front width to choose scale.
def pts(d,h):return np.array([[0,0,h],[2.4,0,h],[2.4,d,h],[0,0,.05],[2.4,0,.05],[2.4,d,.05]],float)
k=np.array([[950,0,495],[0,950,367],[0,0,1]],float)
_,r,t=cv2.solvePnP(pts(3.8,1),uv,k,None,flags=cv2.SOLVEPNP_ITERATIVE)
x0=np.r_[r.ravel(),t.ravel(),950,3.8,1]
def residual(v):
 kk=k.copy();kk[0,0]=kk[1,1]=v[6]
 proj=cv2.projectPoints(pts(v[7],v[8]),v[:3],v[3:6],kk,None)[0][:,0]
 return np.r_[(proj-uv).ravel(),(v[6]-949)/180,(v[8]-1)/.1]
r=least_squares(residual,x0,bounds=(np.r_[[-np.inf]*6,650,2,.7],np.r_[[np.inf]*6,1600,6,1.5]),max_nfev=2000)
v=r.x;rot=cv2.Rodrigues(v[:3])[0]
camera=Camera('reference',991,736,v[6],v[6],495,367,rot,v[3:6])
record={'camera':camera.to_dict(),'width':2.4,'depth':v[7],'height':v[8], 'landmarks_px':uv.tolist(),'reprojected_px':camera.project(pts(v[7],v[8]))[0].tolist(),'rmse_px':float(np.sqrt(np.mean(residual(v)[:12]**2))), 'scale_assumption':'2.4m front width, not a measured dimension','camera_position':camera.position.tolist()}
(out/'fit.json').write_text(json.dumps(record,indent=2))
print(json.dumps(record,indent=2))
