"""Inspect the preserved episode's generated USD with the installed Isaac USD Python."""
import csv,json,sys,math
from pathlib import Path
from xml.etree import ElementTree as ET
from pxr import Usd
d=Path(__file__).resolve().parent
xml=ET.parse(d.parents[1]/'data/openarm_description/openarm_bimanual.urdf')
s=Usd.Stage.Open(sys.argv[1])
joints={p.GetName():p for p in s.Traverse() if 'Joint' in p.GetTypeName()}
rows=[]
for j in xml.findall('joint'):
 p=joints[j.get('name')]
 def attr(n):return p.GetAttribute('physics:'+n).Get()
 lim=j.find('limit') if j.get('type')!='fixed' else None;mult=math.pi/180 if j.get('type')=='revolute' else 1
 rows.append(dict(joint=j.get('name'),type=j.get('type'),parent=j.find('parent').get('link'),child=j.find('child').get('link'),usd_bodies=[str(p.GetRelationship('physics:body'+str(i)).GetTargets()) for i in (0,1)],urdf_axis=j.find('axis').get('xyz') if j.find('axis') is not None else '',usd_axis=str(attr('axis')),urdf_lower=lim.get('lower') if lim is not None else '',usd_lower=mult*attr('lowerLimit') if lim is not None else '',urdf_upper=lim.get('upper') if lim is not None else '',usd_upper=mult*attr('upperLimit') if lim is not None else '',urdf_speed=lim.get('velocity') if lim is not None else '',usd_speed=mult*(p.GetAttribute('physxJoint:maxJointVelocity').Get() or 0) if lim is not None else '',urdf_origin=j.find('origin').attrib if j.find('origin') is not None else {},usd_local0=str(attr('localPos0')),usd_local1=str(attr('localPos1')),usd_rot0=str(attr('localRot0')),usd_rot1=str(attr('localRot1'))))
with (d/'joint_model.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
mesh=[]
for p in Usd.PrimRange.Stage(s,Usd.TraverseInstanceProxies()):
 if p.GetTypeName()=='Mesh' and '/collisions/' in str(p.GetPath()):
  mesh.append(str(p.GetPath()))
print('collider mesh prims',len(mesh))
(d/'usd_meshes.json').write_text(json.dumps(mesh,indent=2))
from pxr import UsdGeom,Gf
import numpy as np, struct
cache=UsdGeom.XformCache()
scales=UsdGeom.GetStageMetersPerUnit(s)
audit=[]
for name in mesh:
 prim=s.GetPrimAtPath(name)
 link=name.split('/')[2]
 node=xml.find(f".//link[@name='{link}']/collision")
 m=node.find('geometry/mesh')
 stl=d.parents[1]/'data/openarm_description'/m.get('filename')
 buf=stl.read_bytes(); n=struct.unpack_from('<I',buf,80)[0]
 tris=np.ndarray((n,12),'<f4',buf,84,(50,4))[:,3:].reshape(-1,3).astype(float)
 from scipy.spatial.transform import Rotation as R
 origin=node.find('origin')
 tris*=np.fromstring(m.get('scale'),sep=' ')
 tris=R.from_euler('xyz',np.fromstring(origin.get('rpy','0 0 0'),sep=' ')).apply(tris)+np.fromstring(origin.get('xyz','0 0 0'),sep=' ')
 rel,_=cache.ComputeRelativeTransform(prim,s.GetPrimAtPath('/openarm/'+link))
 usd=np.array([rel.Transform(Gf.Vec3d(*pt)) for pt in UsdGeom.Mesh(prim).GetPointsAttr().Get()])*scales
 audit.append(dict(link=link,file=m.get('filename'),urdf_aabb=np.r_[tris.min(0),tris.max(0)].tolist(),usd_aabb=np.r_[usd.min(0),usd.max(0)].tolist(),max_bounds_error_m=float(np.max(abs(np.r_[tris.min(0)-usd.min(0),tris.max(0)-usd.max(0)])))))
(d/'mesh_bounds.json').write_text(json.dumps(audit,indent=2))
