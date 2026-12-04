import sys
from pathlib import Path
import csv,json
from collections import Counter
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
d=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else Path(__file__).resolve().parent
fig,ax=plt.subplots(2,2,figsize=(12,7),sharex=True,layout='constrained')
stats=[]
for tag in ['A','B','C0','C3','C5','C10','D','E0','E3','E5','E10']:
 p=d/tag;r=list(csv.DictReader((p/'samples.csv').open()))
 s=[x for x in r if float(x['step']).is_integer()];mid=[x for x in r if not float(x['step']).is_integer()]
 z=np.load(p/'trajectory.npz');arm=[i for i,n in enumerate(z['names']) if 'finger' not in n];q=z['joints'][:,arm]
 dq=np.rad2deg(np.diff(q,axis=0));t=json.loads((p/'times.json').read_text())
 original=tag in ('A','D')
 src=Path(__file__).resolve().parent.parent/'trajectory_selection_68_verified'/('18' if tag[0] in 'DE' else '0')
 cost=json.loads((src/'replay.json').read_text())['seconds'] if original else t['solve']
 failures=Counter(x['solver_failure'] for x in s if x['solver_failure'])
 bad=np.array([bool(x['primary']) for x in s])
 ok=np.array([float(x['tcp_m'])<=.02 and float(x['tcp_rad'])<=.45 for x in s])
 lim=np.tile([2.175]*4+[2.61]*3,2)
 velocity_bad=np.any(np.abs(np.deg2rad(dq))*60>lim+1e-7,axis=1)
 step=277-14-1
 row=dict(group=tag,collision_steps=sum(bad),events=sum(bad&~np.r_[False,bad[:-1]]),clearance_mm=min(float(x['min_m']) for x in r)*1000,mid_collisions=sum(bool(x['primary']) for x in mid),unexpected_steps=sum(bool(x['unexpected']) for x in s),unexpected_mid=sum(bool(x['unexpected']) for x in mid),holding_intersection_steps=sum(bool(x['holding']) for x in s),max_first_reported_unexpected_depth_mm=1000*max(float(x['unexpected_depth_m']) for x in r),tcp_pass=ok.mean(),tcp_max_mm=1000*max(float(x['tcp_m']) for x in s),tcp_max_deg=np.rad2deg(max(float(x['tcp_rad']) for x in s)),max_step_deg=abs(dq).max(),max_speed_rad_s=np.deg2rad(abs(dq).max())*60,velocity_bad_steps=sum(velocity_bad),J3_277_deg=dq[step,9],J5_277_deg=dq[step,11],failed_solves=sum(failures.values()) if not original else None,violating_samples=sum(bool(x['violations']) for x in r),kinematic_episode_pass=int(ok.all() and not failures and not velocity_bad.any() and not any(x['violations'] for x in r)),generation_s=cost,offline_total_s=t['total'],failures=json.dumps(failures))
 stats.append(row)
 for j in range(2):
  for h,k in enumerate([9,11]):
   if (tag[0] in 'ABC')==(j==0):ax[j,h].plot(z['step'],np.rad2deg(q[:,k]),label=tag,lw=1)
for j in range(2):
 for h in range(2):
  a=ax[j,h];a.axvline(277,color='black',ls=':',lw=1);a.set_ylabel('Right J%d (deg)'%([3,5][h]));a.legend(ncol=3,fontsize=8);a.set_xlabel('Simulation step')
fig.savefig(d/'joints.png',dpi=150)
with (d/'comparison.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=stats[0]);w.writeheader();w.writerows(stats)
for r in stats:print(r['group'],*[round(float(r[k]),3) for k in ('collision_steps','events','clearance_mm','mid_collisions','unexpected_steps','tcp_pass','tcp_max_mm','tcp_max_deg','max_speed_rad_s','J5_277_deg','generation_s')],r['failed_solves'])
