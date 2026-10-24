import os
"""Reference-driven laboratory scene recipe; dimensions are single-view assumptions."""
from pathlib import Path
import json, math, sys
import numpy as np
import trimesh
from photara_forge.scene.graph import SceneGraph, PartNode
from photara_forge.scene.geometry import build_scene_meshes
from photara_forge.reference.camera import Camera
from photara_forge.evaluator.mesh_quality import aggregate_mesh_quality

ROOT=Path(os.environ.get('PHOTARA_SCENE_OUT', 'outputs/studio1_scene')).resolve()
fit=json.loads((ROOT/'fit.json').read_text()); cam=Camera.from_dict(fit['camera'])
H=fit['height'];W=2.4;D=fit['depth'];parts={};materials={};groups={}
def add(name,kind,pars,pos=(0,0,0),rot=(0,0,0),mat='cabinet',group='island'):
 p=PartNode(name,kind,pars,transform=dict(position=list(pos),rotation_euler_deg=list(rot),scale=[1,1,1]))
 parts[name]=p;materials[name]=mat;groups[name]=group
 return p

def box(n,pos,size,mat='cabinet',group='island',rot=(0,0,0)):
 return add(n,'box',{'extents':list(size)},pos,rot,mat,group)
def cyl(n,pos,r,h,mat='metal',group='fixtures',rot=(0,0,0)):
 return add(n,'cylinder',dict(radius=r,height=h,sections=32),pos,rot,mat,group)
def ball(n,pos,r,mat='red',group='extraction'):
 return add(n,'sphere',dict(radius=r,subdivisions=2),pos,mat=mat,group=group)
def tube(n,path,r=.015,mat='metal',group='fixtures'):
 return add(n,'tube',dict(path=np.array(path).tolist(),radius=r,sections=16,subdivisions=6 if 'faucet' in n or 'gooseneck' in n else 0),mat=mat,group=group)
def at(u,v,z=None,axis=2,value=None):
 p=cam.unproject(np.array([[u,v]]),np.ones(1))[0];direction=p-cam.position
 value=z if value is None else value
 return cam.position+direction*((value-cam.position[axis])/direction[axis])
def segment(n,a,b,r,mat='metal',group='fixtures'):
 return tube(n,[a,b],r,mat,group)
# Freestanding cabinetry: carcass, reveal gaps, toe kick, doors and drawers.
box('island_carcass_floor',(W/2,D/2,.14), (W-.10,D-.10,.045),'frame')
for n,x in [('left',.07),('right',W-.07)]:box('carcass_side_'+n,(x,D/2,H/2),(.045,D-.10,H-.14),'frame')
box('carcass_rear',(W/2,D-.06,H/2),(W-.10,.045,H-.14),'frame')
box('toe_kick',(W/2,D/2,.09),(W-.22,D-.22,.16),'dark')
for i,(a,b) in enumerate([(.05,.62),(.64,1.73),(1.75,2.35)]):
 box(f'front_panel_{i}',((a+b)/2,.006,H*.5),(b-a,.035,H-.14),'cabinet')
 if i==1:
  box('front_drawer',((a+b)/2,-.018,H-.18),(b-a-.025,.025,.22),'cabinet')
  box('front_drawer_pull',((a+b)/2,-.041,H-.285),(.95,.015,.012),'aluminum')
  for j in range(2):
   box(f'front_door_{j}',(a+(b-a)*(j+.5)/2,-.019,.365),((b-a)/2-.02,.024,.5),'cabinet')
for i in range(6):
 y=.09+(D-.18)*(i+.5)/6
 box(f'right_door_{i}',(W-.01,y,H*.43),(.033,(D-.18)/6-.018,H*.67),'cabinet')
 box(f'right_drawer_{i}',(W-.002,y,H-.16),(.042,(D-.18)/6-.018,.19),'cabinet')
 box(f'right_pull_{i}',(W+.024,y,H-.245),(.012,(D-.18)/6-.055,.012),'aluminum')
# Table slabs form an actual open recess, no painted-on sink.
xa,xb,ya,yb=.70,1.48,.19,.67
for n,x,y,sx,sy in [('left',xa/2,D/2,xa,D),('right',(xb+W)/2,D/2,W-xb,D),
 ('front',(xa+xb)/2,ya/2,xb-xa,ya),('rear',(xa+xb)/2,(yb+D)/2,xb-xa,D-yb)]:
 box('worktop_'+n,(x,y,H),(sx,sy,.045),'slate')
box('sink_bottom',((xa+xb)/2,(ya+yb)/2,H-.18),(xb-xa-.02,yb-ya-.02,.025),'sink')
for n,pos,size in [('a',(xa+.014,(ya+yb)/2,H-.09),(.025,yb-ya,.18)),('b',(xb-.014,(ya+yb)/2,H-.09),(.025,yb-ya,.18)),('c',((xa+xb)/2,ya+.014,H-.09),(xb-xa,.025,.18)),('d',((xa+xb)/2,yb-.014,H-.09),(xb-xa,.025,.18))]:box('sink_wall_'+n,pos,size,'sink')
cyl('sink_drain',((xa+xb)/2,(ya+yb)/2,H-.162),.035,.003,'metal')
# Black splash divider behind tap; shelf supports run across the table.
box('splash_divider',(1.22,.91,H+.14),(1.95,.045,.28),'dark')
for i,x in enumerate([.63,1.50,2.23]):
 box(f'rack_upright_{i}',(x,1.83,H+.55),(.065,.09,1.15),'rack','rack')
 box(f'socket_{i}',(x,1.767,H+.095),(.075,.03,.13),'ivory','rack')
 for j in range(2):box(f'socket_slots_{i}_{j}',(x-.016+j*.032,1.749,H+.097),(.008,.005,.027),'dark','rack')
for i,z in enumerate([H+.48,H+.94]):
 box(f'shelf_{i}',(1.69,1.84,z),(1.46,.53,.035),'slate','rack')
 for side,y in enumerate([1.56,2.12]):
  box(f'shelf_rail_{i}_{side}',(1.69,y,z+.052),(1.50,.022,.028),'aluminum','rack')
 for x in [.94,2.44]:box(f'shelf_end_{i}_{x}',(x,1.84,z+.046),(.018,.57,.018),'metal','rack')
# Peg drying board faces camera, hanging off left rack end.
board_center=at(548,215,1.80)
box('drying_board',board_center,(.68,.045,1.00),'dark','drying',rot=(0,0,8))
for row in range(6):
 for col in range(5):
  p=board_center+np.array([-.26+col*.13,-.035,-.39+row*.155])
  segment(f'drying_peg_{row}_{col}',p,p+np.array([-.012,-.15,.10]),.009,'dark','drying')
# Main gooseneck tap, reference stroke lifted into a vertical plane.
tapbase=at(516,417,H+.03)
axis_x=tapbase[0]; axis_y=tapbase[1]
cyl('tap_mount',tapbase,.042,.02,'white')
path=[]
for u,v in [(516,416),(515,370),(513,322),(507,276),(495,253),(484,255),(476,273),(477,296)]:
 path.append(at(u,v,axis=1,value=axis_y))
tube('gooseneck_tap',path,.015,'white')
segment('tap_crossbar',at(455,360,axis=1,value=axis_y),at(545,360,axis=1,value=axis_y),.013,'white')
for n,u in [('left',454),('right',540)]:
 p=at(u,355,axis=1,value=axis_y);ball('tap_handle_'+n,p,.026,'green','fixtures')
# Gas and water service beside faucet.
p=at(585,422,H+.02);cyl('gas_base',p,.038,.02,'red');segment('gas_stem',p,p+[0,0,.27],.014,'red');
segment('gas_crossbar',p+[-.07,0,.23],p+[.07,0,.23],.011,'red')
for dx in [-.055,.055]:cyl('gas_valve_'+str(dx),p+[dx,0,.27],.016,.03,'dark')
tube('gas_hose',[p+[.03,0,.18],p+[.10,.02,.28],p+[.07,.04,.47]],.008,'gray')
# Left rear wall counter, top edge measured at same assumed height.
a=at(0,375,H);b=at(423,333,H);mid=(a+b)/2;length=np.linalg.norm((b-a)[:2]);angle=math.degrees(math.atan2(b[1]-a[1],b[0]-a[0]))
# local x along front edge, local y toward rear wall
along=(b-a)/length;inside=np.array([-along[1],along[0],0])
if inside[0]>0:inside=-inside
mid=mid+inside*.29
box('wall_counter_body',(mid[0],mid[1],H/2),(length,.58,H-.10),'frame','wall_counter',rot=(0,0,angle))
box('wall_counter_top',(mid[0],mid[1],H),(length+.08,.68,.045),'slate','wall_counter',rot=(0,0,angle))
for i in range(7):
 p=a+(b-a)*(i+.5)/7
 box(f'wall_counter_door_{i}',(p[0],p[1],H*.42),(length/7-.018,.025,H*.69),'cabinet','wall_counter',rot=(0,0,angle))
 box(f'wall_counter_drawer_{i}',(p[0],p[1],H-.16),(length/7-.018,.03,.19),'cabinet','wall_counter',rot=(0,0,angle))
# Match cupboard's photographed plane by intersecting four rays with the wall plane.
# Frame and door panels are explicit closed hexahedra; not image billboards.
def polybox(n,corners,thickness,mat,group):
    q=np.array(corners);back=q+inside*thickness
    vertices=np.vstack([q,back]);faces=np.array([[0,1,2],[0,2,3],[4,6,5],[4,7,6],[0,4,5],[0,5,1],[1,5,6],[1,6,2],[2,6,7],[2,7,3],[3,7,4],[3,4,0]])
    mesh=trimesh.Trimesh(vertices,faces,process=True);mesh.fix_normals()
    target=ROOT/'custom';target.mkdir(exist_ok=True);path=target/(n+'.ply');mesh.export(path)
    add(n,'imported_mesh',{'mesh_path':str(path)},mat=mat,group=group)
normal=inside;anchor=mid+inside*.20
def onwall(u,v):
    pp=cam.unproject(np.array([[u,v]]),np.ones(1))[0];ray=pp-cam.position
    return cam.position+ray*(np.dot(anchor-cam.position,normal)/np.dot(ray,normal))
q=np.array([onwall(110,105),onwall(381,126),onwall(381,214),onwall(115,215)])
polybox('wall_cupboard_shell',q,.28,'frame','wall_counter')
def panel(a,b,c,d):
    # Bilinear subdivision of the reference-plane quadrilateral.
    def uv(u,v):return (1-v)*((1-u)*q[0]+u*q[1])+v*((1-u)*q[3]+u*q[2])-inside*.015
    return [uv(a,c),uv(b,c),uv(b,d),uv(a,d)]
for i in range(4):
    lo=i/4+.014;hi=(i+1)/4-.014
    polybox(f'wall_cupboard_door_{i}',panel(lo,hi,.035,.965),.025,'cabinet','wall_counter')
    glass=np.array(panel(lo+.027,hi-.027,.12,.85))-inside*.016
    polybox(f'wall_cupboard_glass_{i}',glass,.008,'glass_dark','wall_counter')
# Shelf supports between wall cabinet and counter.
for u,v in [(123,333),(242,329),(347,325)]:
 p=at(u,v,H+.07);box(f'wall_support_{u}',p+[0,0,.37],(.035,.045,.74),'dark','wall_counter')
p1=at(124,271,1.4);p2=at(367,259,1.4);segment('wall_shelf_rail',p1,p2,.016,'dark','wall_counter')
# Tall gray storage locker visible behind drying board.
p=at(451,319,H*.6);box('locker',p,(.65,.47,1.55),'cabinet','storage')
for i in range(2):
 box(f'locker_door_{i}',(p[0]-.16+i*.32,p[1]-.25,p[2]),(.31,.025,1.50),'cabinet','storage')
# Back sink and tap sit on wall counter; dark panel behind.
p=at(61,355,H+.02);box('wall_sink',p,(.45,.35,.02),'sink','wall_counter');
path=[at(u,v,axis=1,value=p[1]) for u,v in [(61,350),(61,270),(67,251),(78,254),(81,274)]]
tube('wall_faucet',path,.012,'white','wall_counter');box('wall_drying_panel',at(23,302,1.30),(.43,.035,.66),'dark','wall_counter')
# Articulated exhaust arm, from ceiling to red funnel. Keep reference screen-space stroke.
plane_y=.90
joints=[at(u,v,axis=1,value=plane_y) for u,v in [(741,-35),(740,106),(850,104),(899,191),(872,244)]]
for i,(a,b) in enumerate(zip(joints[:-1],joints[1:])):
 delta=b-a;unit=delta/np.linalg.norm(delta)
 segment(f'exhaust_white_{i}',a+unit*.06,b-unit*.065,.047,'white','extraction')
 ball(f'exhaust_elbow_{i}',b,.075,'red','extraction')
 segment(f'exhaust_cuff_a_{i}',a+unit*.015,a+unit*.10,.054,'red','extraction')
 if i>0:
  hub=b+np.array([0,-.064,0]);ball(f'exhaust_hub_{i}',hub,.038,'rack','extraction')
# Funnel mesh has a flared skirt plus hollow opening, aligned from last arm segment.
p=joints[-1];funnel=add('extraction_funnel','lathe',{'profile':[[.045,0],[.055,-.025],[.09,-.075],[.17,-.12],[.17,-.13],[.155,-.13],[.075,-.07],[.035,-.02],[.035,0]],'sections':64},p,rot=(0,35,0),mat='red',group='extraction')
# Stool, chrome foot ring, five star legs and wheels.
p=at(886,452,.67);cyl('stool_seat',p,.215,.055,'dark','stool');cyl('stool_column',(p[0],p[1],.37),.027,.57,'metal','stool')
ring=[[p[0]+.235*math.cos(t),p[1]+.235*math.sin(t),.30] for t in np.linspace(0,2*math.pi,65)]
tube('stool_footring',ring,.012,'metal','stool')
for i in range(5):
 t=2*math.pi*i/5;end=p+np.array([.30*math.cos(t),.30*math.sin(t),-.55]);segment(f'stool_leg_{i}',[p[0],p[1],.16],end,.017,'metal','stool');ball(f'stool_wheel_{i}',end+[0,0,-.045],.045,'dark','stool')
# Architectural context; large floor, simple walls behind all furniture.
box('floor',(0,2,-.045),(12,13,.08),'tile','room')
box('back_wall',(0,5.7,1.65),(12,.10,3.4),'wall','room')
box('left_wall',(-3.6,1.8,1.65),(.10,7.8,3.4),'wall','room')
box('ceiling',(0,2,3.35),(12,13,.06),'wall','room')
# floor joints are real thin dark strips
for i in range(-6,10):
 box(f'floor_joint_x_{i}',(i*.60,2,.0005),(.003,12,.001),'grout','room')
 box(f'floor_joint_y_{i}',(0,i*.60,.0005),(12,.003,.001),'grout','room')
scene=SceneGraph('studio1_laboratory',parts,metadata={'materials':materials,'groups':groups,'source_image':os.environ['PHOTARA_REFERENCE_IMAGE'],'assumptions':['Single reference view: hidden surfaces inferred.','2.4m island width is a scale assumption.','Camera manually landmark-fitted; MoGe depth is a prior, not metric ground truth.'],'camera_fit_rmse_px':fit['rmse_px']})
scene.save(ROOT/'scene.json');meshes=build_scene_meshes(scene)
asset=ROOT/'assets';asset.mkdir(exist_ok=True)
for n,m in meshes.items():m.export(asset/(n+'.obj'))
trimesh.util.concatenate(list(meshes.values())).export(ROOT/'laboratory.obj')
quality=aggregate_mesh_quality(meshes)
(ROOT/'mesh_audit.json').write_text(json.dumps(quality,indent=2))
(ROOT/'recipe_manifest.json').write_text(json.dumps({'parts':len(parts),'faces':sum(len(m.faces) for m in meshes.values()),'assumptions':scene.metadata['assumptions'],'camera':cam.to_dict(),'materials':materials,'groups':groups},indent=2))
print('built',len(parts),'parts',sum(len(m.faces) for m in meshes.values()),'faces',flush=True)
