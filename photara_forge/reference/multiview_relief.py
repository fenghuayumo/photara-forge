"""Bounded multi-view patch-consistency refinement of a radial surface."""
import numpy as np


def fit_multiview_relief(vertices, normals, rotations, translations, intrinsics, images, masks, *, max_offset=.025, steps=17):
    """Return radial offsets in input units and observation/confidence evidence.

    A local tangent patch is reprojected into independently calibrated views.
    Normalized patches reduce diffuse shading sensitivity. Unobserved or flat
    patches retain zero relief; offsets cannot exceed max_offset. This does not
    infer hidden geometry and requires object-only visibility masks.
    """
    import torch
    import torch.nn.functional as F
    device='cuda' if torch.cuda.is_available() else 'cpu'
    T=lambda a:torch.as_tensor(np.array(a,copy=True),dtype=torch.float32,device=device)
    v=T(vertices);normal=F.normalize(T(normals),dim=-1);r=T(rotations);t=T(translations);k=T(intrinsics);im=T(images);mask=T(masks)
    if im.ndim!=3 or mask.shape!=im.shape or len(r)!=len(im):raise ValueError('one grayscale image and visibility mask required per camera')
    axis=torch.zeros_like(v);axis[:,2]=1;axis[normal[:,2].abs()>.9]=T([0,1,0]);u=F.normalize(torch.cross(normal,axis,dim=-1),dim=-1);w=torch.cross(normal,u,dim=-1)
    xy=torch.cartesian_prod(torch.linspace(-1,1,3,device=device),torch.linspace(-1,1,3,device=device));patch=u[:,None,:]*xy[None,:,0:1]*.018+w[:,None,:]*xy[None,:,1:2]*.018
    displacements=torch.linspace(-max_offset,max_offset,steps,device=device);offsets=[];confidences=[];coverage=[]
    for start in range(0,len(v),512):
        vv=v[start:start+512];nn=normal[start:start+512];pts=vv[:,None,None,:]+nn[:,None,None,:]*displacements[None,:,None,None]+patch[start:start+512,None,:,:]
        pc=torch.einsum('bij,nsqj->bnsqi',r,pts)+t[:,None,None,None,:];uv=pc[...,:2]/pc[...,2:];uv=uv*k[:,None,None,None,0:2]+k[:,None,None,None,2:4];h,width=im.shape[-2:];grid=uv/T([width-1,h-1])*2-1;shape=grid.shape;grid=grid.reshape(len(im),-1,9,2)
        samples=F.grid_sample(im[:,None],grid,align_corners=True)[:,0].reshape(shape[:-1]);vis=F.grid_sample(mask[:,None],grid,align_corners=True)[:,0].reshape(shape[:-1]).mean(-1)>.98
        camera_v=torch.einsum('bij,nj->bni',r,vv)+t[:,None,:];camera_n=torch.einsum('bij,nj->bni',r,nn);angle=(-camera_n*F.normalize(camera_v,dim=-1)).sum(-1);weights=angle.clamp_min(0)**4*vis[:,:,steps//2];best=weights.argmax(0);ar=torch.arange(len(vv),device=device)
        mean=samples.mean(-1,keepdim=True);std=samples.std(-1,keepdim=True).clamp_min(.02);patches=(samples-mean)/std;ref=patches[best,ar];error=(patches-ref[None]).abs().mean(-1);valid=vis&(angle[:,:,None]>.4);valid[best,ar]=False;error=torch.where(valid,error,torch.full_like(error,10.));cost=error.min(0).values;cost=cost+.05*(displacements[None]/max_offset)**2;prob=torch.softmax(-cost*12,dim=-1);off=(prob*displacements).sum(-1);cov=valid[:,:,steps//2].any(0);texture=std[best,ar,steps//2,0]>.025;gain=(cost[:,steps//2]-cost.min(-1).values).clamp_min(0);confidence=(gain/.15).clamp(0,1)*cov*texture;offsets.append((off*confidence).cpu().numpy());confidences.append(confidence.cpu().numpy());coverage.append(cov.cpu().numpy())
    return np.concatenate(offsets),{'confidence':np.concatenate(confidences),'observed_by_two_views':np.concatenate(coverage)}
