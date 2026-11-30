"""Common data and operator for the recovered early-accuracy study."""
import json
from pathlib import Path
import pickle
import sys

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT/"source"
sys.path.insert(0,str(SOURCE))
import paper_react_jax as base
import numpy as np
import jax
import jax.numpy as jnp
from jax import random

CFG=json.loads((SOURCE/"config.json").read_text())
ORIGINAL=json.loads((SOURCE/"dataset_published.json").read_text())
PREP=json.loads((SOURCE/"preprocessing_published.json").read_text())
LO=np.asarray(PREP["minimum"])
SPAN=np.asarray(PREP["span"])
REP=np.asarray(PREP["representative_indices"])
NAMES=("T","H2","H","O2","H2O")
DT=CFG["reconstruction_choices"]["reference_dt_s"]
LAG=CFG["reported"]["feedback_step_s"]
UNIT=CFG["reconstruction_choices"]["time_unit_s"]
OFFSET=round(LAG/DT)
SEED=67251130


def read(path):
    return json.loads(Path(path).read_text())


def deserialize(path):
    with Path(path).open("rb") as f:
        return pickle.load(f)


def load_states(split):
    path=ROOT/"data"/f"{split}.npz"
    manifest=read(ROOT/"data_manifest.json")
    assert base.sha(path)==manifest["files"][split]["sha256"]
    with np.load(path,allow_pickle=False) as f:
        return f["states"] if split.startswith("new_") or split=="val_extrapolation" else f["states"][:,:,REP]


def make_operator(positive,identity=False):
    physical=-1-2*LO[1:]/SPAN[1:]
    floor32=physical.astype(np.float32)
    floor32=np.where(floor32.astype(np.float64)<physical,np.nextafter(floor32,np.float32(np.inf)),floor32)
    assert np.all(((floor32.astype(np.float64)+1)*.5*SPAN[1:]+LO[1:])>=0.)
    floor=jnp.asarray(floor32)

    def forward(p,x,t):
        z=base.model(p,x,jnp.maximum(t,1e-12) if identity else t,UNIT)
        if positive:
            z=jnp.concatenate((z[:,:1],floor+.01*jax.nn.softplus((z[:,1:]-floor)/.01)),axis=1)
        if identity:
            gate=-jnp.expm1(-t/(.25e-6))
            if positive:
                # Blend nonnegative distances from the exact species floor, to
                # avoid floating-point cancellation around a zero concentration.
                mass=floor+(1.-gate)*(x[:,1:]-floor)+gate*(z[:,1:]-floor)
                temp=x[:,:1]+gate*(z[:,:1]-x[:,:1])
                z=jnp.concatenate((temp,mass),axis=1)
            else:
                z=x+gate*(z-x)
            z=jnp.where(t==0.,x,z)
        return z
    return forward


def dense_predictor(forward,n, offset=OFFSET, total=25):
    t=jnp.tile(jnp.arange(1,offset+1,dtype=jnp.float32)[:,None]*DT,(n,1))
    @jax.jit
    def predict(params,initial):
        def step(state,_):
            z=forward(params,jnp.repeat(state,offset,axis=0),t).reshape(n,offset,5)
            return z[:,-1,:],z
        data=jax.lax.scan(step,initial,None,length=total)[1]
        return jnp.concatenate((initial[:,None,:],data.transpose(1,0,2,3).reshape(n,-1,5)),axis=1)
    return predict


def statistics(truth,pred):
    full=np.array([base.nrmse(a,b) for a,b in zip(truth,pred)])
    early=np.array([base.nrmse(a[:1001],b[:1001]) for a,b in zip(truth,pred)])
    dense_good=np.array([base.valid(x) for x in pred])
    valid=np.array([base.valid(x[OFFSET::OFFSET]) for x in pred])
    worst=np.maximum(np.max(full,axis=1),np.max(early,axis=1))
    worst=np.where(np.isfinite(worst),worst,np.inf)
    passed=worst<=.1
    return dict(full_curve=int((np.isfinite(full).all(axis=1)&(full.max(axis=1)<=.1)).sum()),
        curve_both=int(passed.sum()),strict_both=int((passed&dense_good).sum()),
        boundary_complete=int(valid.sum()),dense_valid=int(dense_good.sum()),
        median_worst=float(np.median(worst)),median_early=float(np.median(early.max(axis=1))))


def validate_setup(forward):
    truth=np.concatenate((load_states("val"),load_states("val_extrapolation")))
    predictor=dense_predictor(forward,len(truth))
    initial=jnp.asarray(base.encode(truth[:,0,:],LO,SPAN))
    def score(params):
        pred=base.decode(np.asarray(predictor(params,initial)),LO,SPAN)
        pred[:,0,:]=truth[:,0,:]
        return {"interp":statistics(truth[:12],pred[:12]),"extrap":statistics(truth[12:],pred[12:])}
    return score


def rank(result):
    a,b=result["interp"],result["extrap"]
    return min(a["strict_both"],b["strict_both"]),a["strict_both"]+b["strict_both"],-max(a["median_worst"],b["median_worst"])


def vectorize_record(result):
    return {f"{split}_{name}":v for split,x in result.items() for name,v in x.items()}
