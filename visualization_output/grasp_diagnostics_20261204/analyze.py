from pathlib import Path
import csv,json,itertools
import numpy as np
from scipy.spatial.transform import Rotation as R
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
out=Path(__file__).resolve().parent
src=out.parent/'trajectory_selection_68_verified'
def read(p):return json.loads(p.read_text())
def put(name,rows):
 with (out/name).open('w') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def rot(q):return R.from_quat(np.roll(q,-1,axis=-1))
def runs(seq):return [[g[0],g[-1]] for _,v in itertools.groupby(enumerate(sorted(set(seq))),lambda x:x[1]-x[0]) if (g:=[t for _,t in v])]
def phase(t):
 if t<176:return 'approach'
 if t<422:return 'grasp'
 if t<428:return 'handoff'
 if t in (428,494):return 'release'
 if t<494:return 'grasp'
 if t<561:return 'retreat'
 return 'idle'
stats=[];axes=[];events=[];extra={};jrows=[]
fig,axs=plt.subplots(2,1,figsize=(10,6),layout='constrained')
fig2,bx=plt.subplots(figsize=(10,4),layout='constrained')
for idx,cid in enumerate((0,16,18,52,44)):
 d=src/str(cid);z=np.load(d/'trajectory.npz');t=z['count'];q=z['joints'];cl=z['closed'];tar=z['targets'];ee=z['ee']
 angle=np.column_stack([np.rad2deg((rot(tar[:,i,3:]).inv()*rot(ee[:,i,3:])).magnitude()) for i in (0,1)])
 if cid==44:
  print('44 failures',[(runs(t[angle[:,i]>np.rad2deg(.45)]),angle[:,i].max()) for i in (0,1)]);break
 hits=list(csv.DictReader((d/'collision_pairs.csv').open())); main=[(int(h['count']),h['link_a']+'/'+h['link_b']) for h in hits if h['category']!='finger_can']
 for p in ('approach','grasp','handoff','release','retreat','idle'):
  sub=[(s,n) for s,n in main if phase(s)==p]; rr=runs([s for s,n in sub])
  stats.append(dict(id=cid,phase=p,steps=sum(phase(s)==p for s in t),collision_steps=len(set(s for s,n in sub)),events=len(rr),unique_pairs=len(set(n for s,n in sub))))
 for pair in sorted(set(n for s,n in main)):
  for a,b in runs([s for s,n in main if n==pair]):events.append(dict(id=cid,pair=pair,start=a,end=b,steps=b-a+1))
 bx.scatter([s for s,n in main],[idx]*len(main),s=8,color='firebrick')
 hands=read(d/'handoff.json')['hands']
 for side in hands:
  g=rot(np.array(hands[side]['grasp_candidates'][0]['orientation']))
  for space,rr in [('object',g),('world_at_422',rot(z['objects'][422-14,3:])*g)]:
   for axis,vec in zip('XYZ',rr.as_matrix().T):axes.append(dict(id=cid,hand=side,frame=space,axis=axis,x=vec[0],y=vec[1],z=vec[2]))
 j5=np.rad2deg(q[:,9]);u=np.rad2deg(np.unwrap(q[:,9]))
 for s,v,w in zip(t,j5,u):jrows.append(dict(id=cid,step=s,right_j5_deg=v,unwrapped_deg=w))
 axs[0].plot(t,j5,label=str(cid),alpha=.6);axs[1].plot(t,np.rad2deg(q[:,8]),label=str(cid))
 mask=(t>=525)
 print(cid,'J5',j5[262:264],'tail joint range rad left',np.ptp(q[mask,:14:2],axis=0).max(),'idle only',np.ptp(q[t>=561,:14:2],axis=0).max(),'left target range idle',np.ptp(tar[t>=561,0],axis=0).max(),'max left joint step deg',np.max(abs(np.diff(np.rad2deg(q[:,:14:2]),axis=0))))
put('phases.csv',stats);put('events.csv',events);put('axes.csv',axes);put('joints.csv',jrows)
for ax,side in zip(axs,['Right','Left']):
 ax.set_ylabel(side+' J5 (deg)');ax.axvline(277,ls=':',color='gray');ax.legend(ncols=4)
axs[1].set_xlabel('Simulation step');fig.savefig(out/'joint_timeseries.png',dpi=160)
for a,b,p in [(14,176,'approach'),(176,422,'right grasp'),(422,428,''),(428,494,'transfer'),(494,561,'retreat'),(561,700,'idle')]:
 bx.axvspan(a,b,color=('steelblue' if a in (14,422,494) else 'gray'),alpha=.12);bx.text((a+b)/2,3.4,p,ha='center',fontsize=8)
for x in (422,428,494):bx.axvline(x,lw=1,ls=':')
bx.set(yticks=range(4),yticklabels=['Baseline','16','18','52'],ylim=(-.6,3.8),xlabel='Simulation step',title='Primary collision steps (red)');fig2.savefig(out/'collision_timeline.png',dpi=160)
