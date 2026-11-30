"""Recreate a common warm start; no claim of archived checkpoint identity."""
import time
from copy import deepcopy
from common import *


def main():
    train=jnp.asarray(base.encode(load_states("train"),LO,SPAN))
    validation=jnp.asarray(base.encode(load_states("val"),LO,SPAN))
    _,fixed=base.draw(random.PRNGKey(9321),validation,CFG["execution"]["validation_batch"],OFFSET,DT)
    out=ROOT/"baseline"
    out.mkdir(exist_ok=False)
    started=time.monotonic()
    history=[]
    stage="published_first_5000"
    init,get,_,_=base.compiled_training(CFG,train,200)
    state=init(base.initial_params(CFG))
    key=random.PRNGKey(CFG["execution"]["seed"])
    update=0
    old_sha={5000:"ea98d738b7d20bb1925f95c0b880461e010b8b94dbafe26e13edcc03084cc039",
             9000:"6aa095f34c0b3320b620125e0b1b6ecfbc9808d8f33929a01abd00c0edf89231"}
    records={}
    def save(t):
        path=out/f"update_{t}.pkl"
        base.save_checkpoint(path,state,key,update)
        digest=base.sha(path)
        records[str(t)]=dict(sha256=digest,
            archived_checkpoint_identical=(digest==old_sha[t] if t in old_sha else None))
    def record(loss,rate,measure=None):
        history.append(dict(update=update,stage=stage,train_mse=loss,rate=rate,
            validation_mse=measure,elapsed_seconds=time.monotonic()-started))
        base.csvout(out/"training.csv",history)
        base.write(out/"status.json",dict(state="training",update=update,stage=stage,elapsed_seconds=time.monotonic()-started))

    for spec in ((5000,.01,200,"published_first_5000"),
                 (7000,.01,500,"prior_lr_continuation"),
                 (9000,.003,500,"prior_lr_reduced")):
        final,rate,count,stage=spec
        at_rate=deepcopy(CFG)
        at_rate["reported"]["learning_rate"]=rate
        _,get,validation_loss,kernel=base.compiled_training(at_rate,train,count)
        while update<final:
            (state,key,i),losses=kernel(state,key,jnp.asarray(update))
            update=int(i)
            values=np.asarray(losses)
            assert np.isfinite(values).all()
            record(float(values.mean()),rate,float(validation_loss(get(state),fixed)) if update%1000==0 else None)
        save(update)
        print("Restored",stage,update,records[str(update)],flush=True)

    def early_kernel(positive,stage2):
        forward=make_operator(positive)
        _,move,get=base.optimizers.adam(.0003)
        fixed_tau=jnp.full((4000,1),LAG,dtype=jnp.float32)
        def loss(p,general,aux):
            x,t,y=general
            a,b,c=aux
            values=jnp.stack((jnp.mean((forward(p,x,t)-y)**2),
                              jnp.mean((forward(p,a,fixed_tau)-b)**2),
                              jnp.mean((forward(p,b,fixed_tau)-c)**2)))
            return jnp.dot(values,jnp.asarray([.6,.2,.2],dtype=values.dtype))
        def step(carry,_):
            state,key,idx=carry
            if not stage2:
                key,ka,kt,ke=random.split(key,4)
                key,general=base.draw(key,train,12000,OFFSET,DT)
                ic=random.randint(ka,(4000,),0,len(train))
                at=random.randint(kt,(4000,),0,train.shape[1]-2*OFFSET)
            else:
                key,kg,ki,ks,ka,kc=random.split(key,6)
                i=random.randint(ki,(12000,),0,len(train))
                t=random.randint(ks,(12000,),0,train.shape[1]-OFFSET)
                length=random.randint(ka,(12000,),1,OFFSET+1)
                general=(train[i,t],length[:,None]*DT,train[i,t+length])
                kc,kr,ke=random.split(kg,3)
                ic=random.randint(kc,(4000,),0,len(train))
                at=random.randint(kr,(4000,),0,train.shape[1]-2*OFFSET)
            at=at.at[:1000].set(0)
            at=at.at[1000:2000].set(random.randint(ke,(1000,),1,OFFSET))
            aux=tuple(train[ic,at+k*OFFSET] for k in range(3))
            value,grad=jax.value_and_grad(loss)(get(state),general,aux)
            return (move(idx,grad,state),key,idx+1),value
        @jax.jit
        def segment(state,key,idx):
            return jax.lax.scan(step,(state,key,idx),None,length=250)
        return get,segment

    for final,positive,stage2,stage in ((11000,False,False,"recreate_early_teacher"),
                                       (12000,True,True,"recreate_positive_start")):
        get,kernel=early_kernel(positive,stage2)
        score=validate_setup(make_operator(positive))
        while update<final:
            (state,key,i),losses=kernel(state,key,jnp.asarray(update))
            update=int(i)
            assert np.isfinite(np.asarray(losses)).all()
            record(float(np.asarray(losses).mean()),.0003,None)
        save(update)
        flags=score(get(state))
        base.write(out/f"validation_{update}.json",flags)
        print(stage,update,flags,flush=True)
    base.write(out/"summary.json",dict(status="passed",update=update,elapsed_seconds=time.monotonic()-started,
        checkpoints=records,positive_output=True,archived_checkpoint_file_available=False,validation=flags))
    base.write(out/"status.json",dict(state="complete",update=update,elapsed_seconds=time.monotonic()-started))


if __name__=="__main__":
    main()
