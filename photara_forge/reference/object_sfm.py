"""Foreground-only feature SfM for an independently moving rigid object."""
from pathlib import Path
import json
import cv2
import numpy as np

def reconstruct_object(image_dir, mask_dir, output_dir):
    import pycolmap
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=False)
    reader=pycolmap.ImageReaderOptions();reader.camera_model='SIMPLE_PINHOLE';reader.mask_path=str(mask_dir)
    extract=pycolmap.FeatureExtractionOptions();extract.num_threads=8;extract.sift.peak_threshold=.001;extract.sift.max_num_features=12000
    pycolmap.extract_features(out/'features.db',image_dir,camera_mode=pycolmap.CameraMode.SINGLE,reader_options=reader,extraction_options=extract,device=pycolmap.Device.cpu)
    match=pycolmap.FeatureMatchingOptions();match.num_threads=8;match.guided_matching=True
    verify=pycolmap.TwoViewGeometryOptions();verify.ransac.max_error=2.;verify.ransac.random_seed=0
    pycolmap.match_exhaustive(out/'features.db',matching_options=match,verification_options=verify,device=pycolmap.Device.cpu)
    opts=pycolmap.IncrementalPipelineOptions();opts.num_threads=8;opts.random_seed=0;opts.min_model_size=3;opts.mapper.init_min_num_inliers=30;opts.mapper.init_min_tri_angle=4;opts.mapper.abs_pose_min_num_inliers=15;opts.ba_refine_extra_params=False
    models=pycolmap.incremental_mapping(out/'features.db',image_dir,out/'models',options=opts)
    summaries=[]
    for i,m in models.items():
        summaries.append({'id':i,'registered':m.num_reg_images(),'points':m.num_points3D(),'reprojection_error':m.compute_mean_reprojection_error(),'images':[x.name for x in m.images.values()]})
    (out/'report.json').write_text(json.dumps(summaries,indent=2))
    return models


def reconstruct_rotating_object(image_dir, mask_dir, output_dir, *, focal_px=None):
    """SuperPoint/LightGlue over four in-plane rotations, then robust SfM.

    Only features inside supplied object masks enter the database. Shared
    intrinsics require same-camera images. All matches and alternate models
    remain available; registration count alone is not a geometric pass.
    Optional dependencies: torch, lightglue and pycolmap.
    """
    import itertools
    import torch
    import pycolmap
    from lightglue import SuperPoint, LightGlue
    from lightglue.utils import rbd
    from scipy.spatial import cKDTree
    image_dir=Path(image_dir);mask_dir=Path(mask_dir)
    files=sorted(image_dir.glob('*.jpg'))
    if len(files)<2:
        raise ValueError('object SfM requires at least two JPG images')
    first=cv2.imread(str(files[0]))
    if first is None:raise ValueError('unreadable input image')
    height,width=first.shape[:2]
    for file in files:
        image=cv2.imread(str(file));mask=cv2.imread(str(mask_dir/(file.name+'.png')),0)
        if image is None or image.shape[:2]!=(height,width) or mask is None or mask.shape!=(height,width) or not mask.any():
            raise ValueError('each image requires a nonempty same-size object mask')
    if focal_px is None:focal_px=1.2*max(width,height)
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=False)
    extractor=SuperPoint(max_num_keypoints=2048,detection_threshold=.0005).eval().cuda();matcher=LightGlue(features='superpoint',filter_threshold=.1).eval().cuda()
    feats=[];files=sorted(Path(image_dir).glob('*.jpg'))
    from scipy.spatial import cKDTree
    db=pycolmap.Database.open(out/'features.db');cam=pycolmap.Camera(model='SIMPLE_PINHOLE',width=width,height=height,params=[focal_px,width/2,height/2]);cid=db.write_camera(cam)
    for i,f in enumerate(files):
     rgb=cv2.cvtColor(cv2.imread(str(f)),cv2.COLOR_BGR2RGB);m=cv2.imread(str(Path(mask_dir)/(f.name+'.png')),0);ys,xs=np.where(m>0);x0,y0=max(0,xs.min()-15),max(0,ys.min()-15);x1,y1=min(width,xs.max()+16),min(height,ys.max()+16);crop=rgb[y0:y1,x0:x1];scale=512/max(crop.shape[:2]);im=cv2.resize(crop,None,fx=scale,fy=scale);H,W=im.shape[:2];allxy=[];fs=[]
     for k in range(4):
      t=torch.from_numpy(np.rot90(im,k).copy()).permute(2,0,1).float().cuda()/255
      with torch.inference_mode():feat=extractor.extract(t,resize=None)
      xy=feat['keypoints'][0].cpu().numpy().copy()
      if k==1:xy=np.c_[W-1-xy[:,1],xy[:,0]]
      if k==2:xy=np.c_[W-1-xy[:,0],H-1-xy[:,1]]
      if k==3:xy=np.c_[xy[:,1],H-1-xy[:,0]]
      xy=xy/scale+[x0,y0];ix=np.rint(xy).astype(int);keep=m[np.clip(ix[:,1],0,height-1),np.clip(ix[:,0],0,width-1)]>0
      for key in ['keypoints','keypoint_scores','descriptors']:feat[key]=feat[key][:,keep]
      xy=xy[keep];indices=[]
      for pt in xy:
       if allxy:
        ds=np.linalg.norm(np.asarray(allxy)-pt,axis=1);idx=int(ds.argmin())
        if ds[idx]>1.5:idx=len(allxy);allxy.append(pt)
       else:idx=0;allxy.append(pt)
       indices.append(idx)
      fs.append((feat,np.array(indices)))
     feats.append(fs);iid=db.write_image(pycolmap.Image(name=f.name,camera_id=cid));db.write_keypoints(iid,np.asarray(allxy,dtype=np.float32));print('features',i,len(allxy),flush=True)
    pairs=[];stats=[]
    for i,j in itertools.combinations(range(len(files)),2):
     candidates=[]
     for k in range(4):
      with torch.inference_mode():res=rbd(matcher({'image0':feats[i][0][0],'image1':feats[j][k][0]}));matches=res['matches'].cpu().numpy()
      mapped=np.c_[feats[i][0][1][matches[:,0]],feats[j][k][1][matches[:,1]]];candidates.extend(mapped.tolist())
     matches=np.unique(np.asarray(candidates,dtype=np.uint32).reshape(-1,2),axis=0);db.write_matches(i+1,j+1,matches);pairs.append(files[i].name+' '+files[j].name);stats.append([i+1,j+1,len(matches)]);print('match',i,j,len(matches),flush=True)
    db.close();(out/'pairs.txt').write_text('\n'.join(pairs));(out/'matches.json').write_text(json.dumps(stats));opt=pycolmap.TwoViewGeometryOptions();opt.ransac.max_error=2;opt.min_num_inliers=12;opt.ransac.random_seed=0;pycolmap.verify_matches(out/'features.db',out/'pairs.txt',opt)
    opts=pycolmap.IncrementalPipelineOptions();opts.num_threads=8;opts.random_seed=0;opts.min_model_size=3;opts.min_num_matches=12;opts.mapper.init_min_num_inliers=25;opts.mapper.init_min_tri_angle=3;opts.mapper.abs_pose_min_num_inliers=12;opts.mapper.abs_pose_max_error=3;opts.ba_refine_extra_params=False
    models=pycolmap.incremental_mapping(out/'features.db',Path(image_dir),out/'models',options=opts)
    summary=[{'id':i,'registered':m.num_reg_images(),'points':m.num_points3D(),'reprojection_error':m.compute_mean_reprojection_error(),'images':[x.name for x in m.images.values()]} for i,m in models.items()];(out/'report.json').write_text(json.dumps(summary,indent=2));print(summary,flush=True)
    return models


def estimate_spherical_rotation(keypoints_a, keypoints_b, circle_a, circle_b, *, seed=0, threshold=.17, trials=500):
    """Robust coarse rotation from sphere-lifted foreground correspondences.

    This is an initializer for bundle adjustment, not calibrated geometry.
    Circles are (cx,cy,radius); negative camera Z is the visible surface normal.
    """
    a=np.asarray(keypoints_a,dtype=float);b=np.asarray(keypoints_b,dtype=float)
    if a.ndim!=2 or a.shape[1:]!=(2,) or b.shape!=a.shape or len(a)<3 or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('at least three finite matching image points are required')
    def lift(x,c):
        c=np.asarray(c,dtype=float)
        if c.shape!=(3,) or not np.isfinite(c).all() or c[2]<=0:raise ValueError('circle must have positive finite radius')
        q=(x-c[:2])/c[2];n=np.c_[q,-np.sqrt(np.maximum(.015,1-(q*q).sum(1)))];return n/np.linalg.norm(n,axis=1,keepdims=True)
    aa,bb=lift(a,circle_a),lift(b,circle_b)
    if not 0<threshold<1 or type(trials) is not int or not 1<=trials<=10000:raise ValueError('invalid RANSAC budget or angular chord threshold')
    def fit(x,y):
        u,_,vt=np.linalg.svd(y.T@x);d=np.eye(3);d[2,2]=np.linalg.det(u@vt);return u@d@vt
    rng=np.random.default_rng(seed);best=np.empty(0,dtype=int)
    for _ in range(trials):
        ids=rng.choice(len(aa),3,replace=False);r=fit(aa[ids],bb[ids]);idx=np.where(np.linalg.norm(aa@r.T-bb,axis=1)<threshold)[0]
        if len(idx)>len(best):best=idx
    if len(best)<3:raise ValueError('no supported spherical rotation')
    rotation=fit(aa[best],bb[best]);residual=np.linalg.norm(aa@rotation.T-bb,axis=1)
    return rotation,np.where(residual<threshold)[0],residual
