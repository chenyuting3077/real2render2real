import csv,sys
from pathlib import Path
import coal,numpy as np
from scipy.spatial.transform import Rotation
out=Path(__file__).resolve().parent
root=out.parents[1]
sys.path.insert(0,str(root/'scripts/openarm'))
from grasp_link_audit import link_models
models,off,_=link_models(root/'data/openarm_description/openarm_bimanual.urdf')
def pose(v):
 return coal.Transform3s(Rotation.from_quat(v[[4,5,6,3]]).as_matrix(),v[:3])
req=coal.CollisionRequest();req.enable_contact=True;req.num_max_contacts=128
with (out/'finger_penetration.csv').open('w') as f:
 w=csv.writer(f);w.writerow(('id','step','finger','holding','reported_contacts','max_abs_contact_depth_mm'))
 for cid in (0,16,18,52):
  p=out.parent/'trajectory_selection_68_verified'/str(cid);t=np.load(p/'trajectory.npz');z=np.load(p/'links.npz');names=list(z['names']);poses=z['poses']
  for i,(s,o,closed) in enumerate(zip(t['count'],t['objects'],t['closed'])):
   for n in [n for n in off if 'finger' in n]:
    m=off[n];a=pose(poses[i,names.index(n)])*coal.Transform3s(m[:3,:3],m[:3,3]);res=coal.CollisionResult()
    if coal.collide(models[n],a,models['can'],pose(o),req,res):
     contacts=res.getContacts();w.writerow([cid,s,n,int(closed[int(n.startswith('openarm_right'))]),len(contacts),1000*max(abs(c.penetration_depth) for c in contacts)])
