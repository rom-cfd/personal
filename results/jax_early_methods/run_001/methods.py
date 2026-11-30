"""Matched adaptive, logarithmic and exact-initial-state loss experiment."""
import argparse
import time
from common import *

ARMS={
    "control":(False,False,False),
    "adaptive":(True,False,False),
    "log_loss":(False,True,False),
    "initial_identity":(False,False,True),
}
UPDATES=1500
CHECK=250
RATE=1e-4
GENERAL=9500
AUX=3500
GROUP=1000


def freeze_combination():
    records={name:read(ROOT/name/"summary.json") for name in ARMS}
    assert all(v["status"]=="passed" for v in records.values())
    considered=sorted((n for n in ARMS if n!="control"),
                      key=lambda name:rank(records[name]["selected"]),reverse=True)
    selected=considered[:2]
    flags=tuple(any(ARMS[n][i] for n in selected) for i in range(3))
    base.write(ROOT/"combined_plan.json",dict(status="frozen_before_training",methods=selected,flags=flags,
        based_on="validation only",shared_start_sha256=read(ROOT/"baseline/summary.json")["checkpoints"]["12000"]["sha256"],
        held_out_used_for_selection=False))
    print("Combination chosen without test data:",selected,flush=True)


def train(name):
    meta=read(ROOT/"baseline/summary.json")
    start=ROOT/"baseline/update_12000.pkl"
    assert meta["status"]=="passed" and base.sha(start)==meta["checkpoints"]["12000"]["sha256"]
    ckpt=deserialize(start)
    assert ckpt["update"]==12000
    flags=ARMS[name] if name!="combined" else tuple(read(ROOT/"combined_plan.json")["flags"])
    adaptive,logarithmic,identity=flags
    path=ROOT/name
    path.mkdir(exist_ok=False)
    reference=load_states("train")
    states=jnp.asarray(base.encode(reference,LO,SPAN))
    onset=jnp.asarray(np.argmax(np.gradient(reference[:,:,0],axis=1),axis=1),dtype=jnp.int32)
    data_early=reference[:,:1001,[2,4]]
    # Scale determined from positive training concentrations, so exact zero is
    # always well defined in the logarithmic loss.
    floors=np.array([max(float(np.quantile(col[col>0],.10)),1e-16)
                     for col in (data_early[:,:,0],data_early[:,:,1])])
    log_ranges=np.log1p(reference[:,:,[2,4]].max(axis=(0,1))/floors)
    floor=jnp.asarray(floors,dtype=jnp.float32)
    ranges=jnp.asarray(log_ranges,dtype=jnp.float32)
    scale=jnp.asarray(SPAN[[2,4]],dtype=jnp.float32)
    lower=jnp.asarray(LO[[2,4]],dtype=jnp.float32)
    forward=make_operator(True,identity)
    measure=validate_setup(forward)
    _,move,get=base.optimizers.adam(RATE)
    tau=jnp.full((AUX,1),LAG,dtype=jnp.float32)
    # A deterministic train-only probe that covers initial short-time queries
    # and fixed 20us targets through the first 100us of each training trajectory.
    i=np.repeat(np.arange(len(reference)),26)
    starts=np.tile(np.r_[np.zeros(6,dtype=int),np.arange(0,1000,50)],len(reference))
    lags=np.tile(np.r_[np.array([1,3,5,10,100,200]),np.zeros(20,dtype=int)+200],len(reference))
    probe_x=jnp.asarray(base.encode(reference[i,starts],LO,SPAN))
    probe_times=jnp.asarray(lags[:,None]*DT,dtype=jnp.float32)
    probe_y=reference[i,starts+lags]
    probe_norm=np.sqrt(np.mean(probe_y**2,axis=0))

    @jax.jit
    def probe(p):
        return forward(p,probe_x,probe_times)

    def choose_weights(p,old):
        pred=base.decode(np.asarray(probe(p)),LO,SPAN)
        errors=np.sqrt(np.mean((pred-probe_y)**2,axis=0))/probe_norm
        normalized=errors/(errors.mean()+1e-12)
        requested=np.clip(normalized,.25,4.)
        requested=requested/requested.mean()
        result=.7*np.asarray(old)+.3*requested
        return jnp.asarray(result/result.mean(),dtype=jnp.float32),errors

    def concentration(z):
        root=jnp.maximum((z[:,jnp.array([2,4])]+1.)*.5*scale+lower,0.)
        return jnp.log1p(root**5/floor)/ranges

    def local_error(p,y,weight):
        components=jnp.mean(((p-y)**2)*weight)
        if logarithmic:
            penalty=jnp.mean((concentration(p)-concentration(y))**2)
            return .75*components+.25*penalty
        return components

    def loss(p,general,aux,weight):
        a,t,y=general
        v0,v1,v2,v3=aux
        q0=forward(p,a,t)
        sequence=[forward(p,v,tau) for v in (v0,v1,v2)]
        losses=jnp.stack((local_error(q0,y,weight),*(local_error(a,b,weight) for a,b in zip(sequence,(v1,v2,v3)))))
        return jnp.dot(losses,jnp.asarray([.55,.15,.15,.15],dtype=losses.dtype)),losses

    def step(carry,_):
        owner,key,index,weight=carry
        key,general_key,ki,ks,ka,kc=random.split(key,6)
        ic=random.randint(ki,(GENERAL,),0,len(states))
        start=random.randint(ks,(GENERAL,),0,states.shape[1]-OFFSET)
        lag=random.randint(ka,(GENERAL,),1,OFFSET+1)
        k1,k2,k3,k4=random.split(kc,4)
        begin=GENERAL-4*GROUP
        start=start.at[begin:begin+2*GROUP].set(0)
        lag=lag.at[begin:begin+GROUP].set(random.randint(k1,(GROUP,),1,11))
        lag=lag.at[begin+GROUP:begin+2*GROUP].set(random.randint(k2,(GROUP,),11,OFFSET+1))
        start=start.at[begin+2*GROUP:begin+3*GROUP].set(random.randint(k3,(GROUP,),1,801))
        center=onset[ic[-GROUP:]]+random.randint(k4,(GROUP,),-OFFSET,OFFSET+1)
        start=start.at[-GROUP:].set(jnp.clip(center,0,states.shape[1]-OFFSET-1))
        general=(states[ic,start],lag[:,None]*DT,states[ic,start+lag])
        k1,k2,k3=random.split(general_key,3)
        rows=random.randint(k1,(AUX,),0,len(states))
        at=random.randint(k2,(AUX,),0,states.shape[1]-3*OFFSET)
        quarter=AUX//4
        at=at.at[:quarter].set(0)
        at=at.at[quarter:2*quarter].set(random.randint(k3,(quarter,),1,OFFSET))
        aux=tuple(states[rows,at+j*OFFSET] for j in range(4))
        (_value,parts),grad=jax.value_and_grad(loss,has_aux=True)(get(owner),general,aux,weight)
        return (move(index,grad,owner),key,index+1,weight),parts

    @jax.jit
    def segment(owner,key,idx,weight):
        return jax.lax.scan(step,(owner,key,idx,weight),None,length=CHECK)

    owner,key,update=ckpt["optimizer"],ckpt["key"],ckpt["update"]
    if identity:
        test=probe_x[:20]
        output=forward(get(owner),test,jnp.zeros((len(test),1),dtype=jnp.float32))
        np.testing.assert_array_equal(output,test)
    weights=jnp.ones(5,dtype=jnp.float32)
    best=measure(get(owner))
    final=best
    selected=update
    base.save_checkpoint(path/"selected.pkl",owner,key,update)
    if adaptive:
        weights,_=choose_weights(get(owner),weights)
    base.write(path/"method.json",dict(flags=flags,source_start_sha256=base.sha(start),
           updates=UPDATES,lr=RATE,arch="restored positive model, conditional zero-time gate" if identity else "restored positive model",
           adaptive="EMA from relative per-variable error on fixed, training-only early probes; clamp normalized weight to .25..4 before normalization",
           logarithmic="normalized log1p concentration penalty on H/H2O, .25 of local training loss",
           log_scales=floors.tolist(),log_ranges=log_ranges.tolist(),
           test_equal_at_tau0=identity))
    def row(losses,stat,seconds):
        return dict(update=update,elapsed_seconds=seconds,
             general_loss=losses[0],first_loss=losses[1],second_loss=losses[2],third_loss=losses[3],
             **dict(zip((f"weight_{name}" for name in NAMES),np.asarray(weights).tolist())),
             **vectorize_record(stat))
    history=[row((None,None,None,None),best,0)]
    base.write(path/"status.json",dict(state="training",update=update,validation=best))
    started=time.monotonic()
    for _ in range(UPDATES//CHECK):
        (owner,key,index,_),parts=segment(owner,key,jnp.asarray(update),weights)
        update=int(index)
        values=np.asarray(parts)
        assert np.isfinite(values).all()
        result=measure(get(owner))
        final=result
        if rank(result)>rank(best):
            selected,best=update,result
            base.save_checkpoint(path/"selected.pkl",owner,key,update)
        history.append(row(values.mean(axis=0),result,time.monotonic()-started))
        base.csvout(path/"validation.csv",history)
        base.write(path/"status.json",dict(state="training",update=update,validation=result,selected_update=selected))
        if adaptive:
            weights,_=choose_weights(get(owner),weights)
    base.save_checkpoint(path/"final.pkl",owner,key,update)
    base.write(path/"summary.json",dict(status="passed",flags=flags,selected_update=selected,final_update=update,
         selected=best,final=final,elapsed_seconds=time.monotonic()-started,
         selected_sha256=base.sha(path/"selected.pkl"),final_sha256=base.sha(path/"final.pkl")))
    base.write(path/"status.json",dict(state="trained",update=update,selected_update=selected))
    print(name,update,selected,final,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=(*ARMS,"combined","freeze"))
    option=parser.parse_args().mode
    if option=="freeze":
        freeze_combination()
    else:
        train(option)
