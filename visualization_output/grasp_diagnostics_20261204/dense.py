"""Interpolate recorded parent-relative link transforms to retain the kinematic tree."""
import csv,sys
from pathlib import Path
from xml.etree import ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation as R
import coal
root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root/'scripts/openarm'))
from grasp_link_audit import link_models
out=Path(__file__).resolve().parent
src=root/'visualization_output/trajectory_selection_68_verified'
urdf=root/'data/openarm_description/openarm_bimanual.urdf'
models,offs,pairs=link_models(urdf)
parents={j.find('child').get('link'):j.find('parent').get('link') for j in ET.parse(urdf).findall('joint')}
names=list(models); ix={n:i for i,n in enumerate(names)}
ab=np.array([(ix[a],ix[b]) for a,b,_ in pairs]); finger=np.array([k=='finger_can' for _,_,k in pairs])
def tf(p):
 t=np.tile(np.eye(4),(len(p),1,1));t[:,:3,:3]=R.from_quat(p[:,[4,5,6,3]]).as_matrix();t[:,:3,3]=p[:,:3];return t
def interpolate(t):
 a=t[:-1]; b=t[1:]; f=np.tile([0,.25,.5,.75],len(a)); rr=R.from_matrix(a[:,:3,:3]); rv=(rr.inv()*R.from_matrix(b[:,:3,:3])).as_rotvec()
 u=np.repeat(a,4,axis=0);u[:,:3,3]+=np.repeat(b[:,:3,3]-a[:,:3,3],4,axis=0)*f[:,None];u[:,:3,:3]=(R.from_matrix(u[:,:3,:3])*R.from_rotvec(np.repeat(rv,4,axis=0)*f[:,None])).as_matrix()
 return np.concatenate((u,t[-1:]))
for cid in (16,18,52):
 d=src/str(cid); z=np.load(d/'links.npz'); tr=np.load(d/'trajectory.npz')
 T={n:tf(v) for n,v in zip(z['names'],z['poses'].swapaxes(0,1))}
 cache={}
 def world(n):
  if n not in cache:
   p=parents.get(n)
   cache[n]=world(p)@interpolate(np.linalg.inv(T[p])@T[n]) if p in T else interpolate(T[n])
  return cache[n]
 mats={n:world(n)@v for n,v in offs.items()}; mats['can']=interpolate(tf(tr['objects']))
 N=len(mats['can'])
 for n,xyz in [('ground',[0,0,0]),('pad',[.27,0,.14])]:
  m=np.eye(4);m[:3,3]=xyz;mats[n]=np.broadcast_to(m,(N,4,4))
 centers=[]; half=[]
 for n in names:
  if n=='ground': centers.append([0]*3);half.append([0]*3);continue
  models[n].computeLocalAABB();box=models[n].aabb_local;centers.append((box.min_+box.max_)/2);half.append((box.max_-box.min_)/2)
 vertices={n:np.asarray(models[n].vertices()) for n in offs}
 req=coal.DistanceRequest(); req.enable_signed_distance=False
 cr=coal.CollisionRequest()
 with (out/f'dense_{cid}.csv').open('x') as f:
  w=csv.writer(f); w.writerow(['step','primary_min_m','nearest_pair','primary_intersections','left_finger1_m','left_finger2_m','right_finger1_m','right_finger2_m','finger_hit_names','left_closed','right_closed'])
  for i,m in enumerate(np.stack([mats[n] for n in names],axis=1)):
   rot=m[:,:3,:3]; xyz=m[:,:3,3]; c=(rot@np.asarray(centers)[:,:,None])[:,:,0]+xyz; h=(abs(rot)@np.asarray(half)[:,:,None])[:,:,0]
   a,b=ab.T; lb=np.linalg.norm(np.maximum(abs(c[a]-c[b])-h[a]-h[b],0),axis=1); ground=b==ix['ground'];lb[ground]=np.maximum(0,(c-h)[a[ground],2])
   poses=[coal.Transform3s(v[:3,:3],v[:3,3]) for v in m]; best=np.inf;hits=[];fh=[];fd={}
   for j in np.argsort(lb):
    if lb[j]>best+1e-9 and not finger[j]:continue
    A,B,k=pairs[j]; ia,ib=ab[j];args=(models[A],poses[ia],models[B],poses[ib])
    if B=='ground': dist=float(np.min(vertices[A]@rot[ia,2]+xyz[ia,2]));hit=dist<=0
    else:
     hit=bool(coal.collide(*args,cr,coal.CollisionResult()))
     dist=0 if hit else coal.distance(*args,req,coal.DistanceResult())
    dist=max(0,dist)
    if finger[j]:
     fd[A]=dist
     if hit:fh.append(A)
    else:
     if dist<best:best=dist;pair=A+'/'+B
     if hit:hits.append(A+'/'+B)
   w.writerow([14+i/4,best,pair,'|'.join(hits),*[fd[n] for n in sorted(fd)],'|'.join(fh),*map(int,tr['closed'][i//4])])
