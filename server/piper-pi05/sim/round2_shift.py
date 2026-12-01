"""Quantify the mismatch between initial simulated postures and held real demonstrations."""
from pathlib import Path
import json,numpy as np
from insertion import HERE
root=HERE/"round2"
man=json.loads((HERE.parent/"dataset/manifest.json").read_text())
sources=[v["id"] for v in man["recordings"]][:-1]
states=[];opens=[];near=[]
for s in sources:
    f=np.load(HERE.parent/"dataset"/s/"labels.npz")
    st=f["state"]; a=f["action"][:,-1]
    states.extend(st[a<=.045])
    opens.append(dict(id=s,n=len(a),fraction_command_open=float(np.mean(a>.045))))
    idx=f["source_index"]
    idx=idx/max(1,int(man["recordings"][len(opens)-1]["raw_rows"])-1)
    near.extend(st[(idx>=.60)&(idx<=.80)&(a<=.045)])
data=np.array(states)
near=np.array(near)
initial=np.array([v["initial"][:7] for v in json.loads((root/"initial-poses.json").read_text())])
def compare(real):
    q1,q99=np.quantile(real,[.01,.99],axis=0)
    dist=np.linalg.norm(initial[:,None,:6]-real[None,:,:6],axis=2)
    return dict(real_rows=len(real),q01=q1.tolist(),q99=q99.tolist(),
                fraction_sim_outside_by_axis=np.mean((initial<q1)|(initial>q99),axis=0).tolist(),
                nearest_real_joint_l2_rad_median=float(np.median(dist.min(axis=1))))
(root/"posture-shift.json").write_text(json.dumps(dict(training_sources=opens,closed_command=compare(data),near_socket_fraction_60_80=compare(near),sim_posture_median=np.median(initial,axis=0).tolist()),indent=2))
