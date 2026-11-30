"""Held-out evaluation and reproducible export of the early-method comparison."""
import csv
import time
import zipfile
from common import *
from methods import ARMS, UPDATES

WINDOWS=(("full_0p5ms",slice(None),25),("early_0p1ms",slice(0,1001),5))


def chosen_models():
    info=read(ROOT/"baseline/summary.json")
    p=ROOT/"baseline/update_12000.pkl"
    assert base.sha(p)==info["checkpoints"]["12000"]["sha256"]
    start=deserialize(p)
    get=base.optimizers.adam(.0001)[2]
    models={"restored_start":(get(start["optimizer"]),False)}
    group=(*ARMS,"combined")
    records={n:read(ROOT/n/"summary.json") for n in group}
    best=max(records,key=lambda n:rank(records[n]["selected"]))
    end_keys=[]
    for n in group:
        m=records[n]
        assert m["status"]=="passed" and m["final_update"]==12000+UPDATES
        for weight in ("selected","final"):
            p=ROOT/n/f"{weight}.pkl"
            assert base.sha(p)==m[f"{weight}_sha256"]
            state=deserialize(p)
            assert state["update"]==m[f"{weight}_update"]
            if weight=="final":
                end_keys.append(state["key"])
            models[f"{n}_{weight}"]=(get(state["optimizer"]),bool(m["flags"][2]))
    for k in end_keys[1:]:
        np.testing.assert_array_equal(end_keys[0],k)
    base.write(ROOT/"selection_frozen.json",dict(status="passed",chosen_model=f"{best}_selected",
        chosen_by_validation=True,heldout_used_for_selection=False,matched_end_rng=True,
        common_checkpoint_sha256=info["checkpoints"]["12000"]["sha256"],
        plan_sha256=base.sha(ROOT/"plan.json"),combination_plan_sha256=base.sha(ROOT/"combined_plan.json"),
        records=records))
    return models,f"{best}_selected"


def evaluate(models):
    cases=[]
    truth_parts=[]
    all_ids=read(ROOT/"cases.json")
    for kind in ("new_interpolation","new_extrapolation","paper_test"):
        group=[c for c in all_ids if c["split"]==kind]
        if kind=="paper_test":
            group=[{**x,"split":"historical_paper"} for x in group]
        cases.extend(group)
        truth_parts.append(load_states(kind))
    truths=np.concatenate(truth_parts)
    assert len(cases)==79
    n=len(truths)
    times=np.arange(5001)*DT
    init=jnp.asarray(base.encode(truths[:,0],LO,SPAN))
    ref_end=truths[:,OFFSET::OFFSET]
    known_x=jnp.asarray(base.encode(truths[:,:-OFFSET:OFFSET].reshape(-1,5),LO,SPAN))
    known_t=jnp.full((len(known_x),1),LAG,dtype=jnp.float32)
    shared={"case_ids":np.asarray([c["case_id"] for c in cases]),"time_s":times,"Cantera":truths}
    predict={};condition={}
    for identity in (False,True):
        forward=make_operator(True,identity)
        predict[identity]=dense_predictor(forward,n)
        condition[identity]=jax.jit(lambda params,operator=forward,inputs=known_x,times=known_t:operator(params,inputs,times))

    results=[];scores=[]
    for name,(params,identity) in models.items():
        trace=base.decode(np.asarray(predict[identity](params,init)),LO,SPAN)
        trace[:,0,:]=truths[:,0,:]
        teacher=base.decode(np.asarray(condition[identity](params)),LO,SPAN).reshape(n,25,5)
        if identity:
            exact=make_operator(True,True)(params,init,jnp.zeros((n,1),dtype=jnp.float32))
            np.testing.assert_array_equal(exact,init)
        shared[name]=trace
        shared[name+"_one_step"]=teacher
        for c,a,b,p,q in zip(cases,truths,trace,ref_end,teacher,strict=True):
            finite=bool(np.isfinite(b).all())
            dense_valid=base.valid(b)
            boundary=base.valid(b[OFFSET::OFFSET])
            full_errors=[]
            one_errors=[]
            for window,sl,count in WINDOWS:
                x=base.nrmse(a[sl],b[sl])
                y=base.nrmse(p[:count],q[:count])
                full_errors.append(float(np.max(x)))
                one_errors.append(float(np.max(y)))
                scores.extend(dict(model=name,**c,variable=v,window=window,
                    diagnostic_NRMSE=float(x[j]) if finite else None,
                    raw_NRMSE=float(x[j]) if finite and boundary else None,
                    known_state_NRMSE=float(y[j])) for j,v in enumerate(NAMES))
            both=bool(finite and max(full_errors)<=.1)
            threshold=.5*(a[-1,0]+a[0,0])
            expected=times[np.flatnonzero(a[:,0]>=threshold)[0]]
            at=np.flatnonzero(b[:,0]>=threshold)
            timing=float(abs(times[at[0]]-expected)*1e6) if len(at) else None
            results.append(dict(model=name,**c,finite=finite,dense_valid=dense_valid,boundary_valid=boundary,
                all_curve=bool(finite and full_errors[0]<=.1),both=both,
                strict_all_curve=bool(dense_valid and full_errors[0]<=.1),strict_both=bool(both and dense_valid),
                conditional_both=bool(max(one_errors)<=.1),full_worst=full_errors[0],early_worst=full_errors[1],
                first_H_ratio=float(q[0,2]/p[0,2]),first_H2O_ratio=float(q[0,4]/p[0,4]),
                min_Y_first_1us=float(np.min(b[:11,1:])),half_rise_error_us=timing))
        print("Evaluated",name,flush=True)
    return cases,shared,results,scores


def summarize(models,rows):
    summary=[]
    splits=("new_interpolation","new_extrapolation","new_all","historical_paper")
    fields=("finite","boundary_valid","dense_valid","all_curve","both","strict_all_curve","strict_both","conditional_both")
    medians=("full_worst","early_worst","first_H_ratio","first_H2O_ratio","half_rise_error_us")
    def has(row,split):
        return row["split"]==split or (split=="new_all" and row["split"].startswith("new_"))
    for split in splits:
        common=set.intersection(*({r["case_id"] for r in rows if r["model"]==name and r["finite"] and has(r,split)} for name in models))
        for name in models:
            x=[r for r in rows if r["model"]==name and has(r,split)]
            paired=[r for r in x if r["case_id"] in common]
            stats={}
            for field in medians:
                v=[r[field] for r in paired if r[field] is not None and np.isfinite(r[field])]
                stats["median_"+field]=float(np.median(v)) if len(v) else None
            summary.append(dict(model=name,split=split,total=len(x),common_finite=len(common),
                **{f:sum(r[f] for r in x) for f in fields},**stats))
    return summary


def plots(cases,profiles,chosen):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    names=list(dict.fromkeys(["Cantera","restored_start","control_final","adaptive_final","log_loss_final","initial_identity_final","combined_final",chosen]))
    palette=("black","#888888","#4477aa","#009e73","#e69f00","#56b4e9","#d55e00","#cc79a7")
    with PdfPages(ROOT/"all_profiles.pdf") as pdf, PdfPages(ROOT/"early_profiles.pdf") as early:
        for i,c in enumerate(cases):
            for out,limit in ((pdf,5001),(early,1001)):
                fig,ax=plt.subplots(2,3,figsize=(12,7),layout="constrained")
                for j,v in enumerate(NAMES):
                    panel=ax.flat[j]
                    for k,name in enumerate(names):
                        panel.plot(profiles["time_s"][:limit]*1e6,profiles[name][i,:limit,j],
                                   color=palette[k],linestyle="-" if name=="Cantera" else "--",
                                   linewidth=1.2,label=name)
                    panel.set_title(v+(" (K)" if j==0 else " mass fraction"))
                    panel.set_xlabel("Time (µs)")
                    panel.grid(alpha=.2)
                ax.flat[5].axis("off")
                handles,labels=ax.flat[0].get_legend_handles_labels()
                ax.flat[5].legend(handles,labels,loc="center",fontsize=7)
                fig.suptitle(f"{c['split']} | T₀={c['T0']:.2f} K, φ={c['phi']:.4f} | 25 x 20 µs")
                out.savefig(fig)
                plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11.5,4.4),layout="constrained")
    for name in (*ARMS,"combined"):
        with (ROOT/name/"validation.csv").open() as handle:
            rows=list(csv.DictReader(handle))
        ts=[int(r["update"]) for r in rows]
        axes[0].plot(ts,[int(r["interp_strict_both"])+int(r["extrap_strict_both"]) for r in rows],"o-",label=name)
        axes[1].semilogy(ts,[max(float(r["interp_median_worst"]),float(r["extrap_median_worst"])) for r in rows],"o-",label=name)
    axes[0].set_title("Strict early and full passes of 24 validation ICs")
    axes[1].set_title("Worse-group median worst NRMSE")
    for axis in axes:
        axis.set_xlabel("Cumulative optimizer updates")
        axis.grid(alpha=.25)
    axes[1].legend(fontsize=8)
    fig.savefig(ROOT/"validation.png",dpi=175)
    plt.close(fig)


def verify(models,cases,scores):
    positions={row["case_id"]:i for i,row in enumerate(cases)}
    checks=0
    windows={name:(s,n) for name,s,n in WINDOWS}
    with np.load(ROOT/"profiles.npz",allow_pickle=False) as data:
        ref=data["Cantera"]
        for model in models:
            prediction=data[model]
            local=data[model+"_one_step"]
            for item in scores:
                if item["model"]!=model:
                    continue
                i=positions[item["case_id"]]
                j=NAMES.index(item["variable"])
                sl,n=windows[item["window"]]
                pairs=((ref[i,sl,j],prediction[i,sl,j],"diagnostic_NRMSE"),
                       (ref[i,OFFSET::OFFSET,j][:n],local[i,:n,j],"known_state_NRMSE"))
                for a,b,column in pairs:
                    if item[column] is not None:
                        independent=np.sqrt(np.mean((a-b)**2))/np.sqrt(np.mean(a*a))
                        assert np.isclose(independent,item[column],rtol=1e-10,atol=1e-13)
                        checks+=1
    return checks


def main():
    started=time.monotonic()
    models,chosen=chosen_models()
    cases,profiles,results,scores=evaluate(models)
    summary=summarize(models,results)
    for name,rows in (("summary.csv",summary),("NRMSE.csv",scores),("case_metrics.csv",results)):
        base.csvout(ROOT/name,rows)
    np.savez_compressed(ROOT/"profiles.npz",**profiles)
    plots(cases,profiles,chosen)
    checks=verify(models,cases,scores)
    files=["common.py","prepare.py","restore_baseline.py","methods.py","evaluate.py","data_manifest.json",
           "plan.json","combined_plan.json","cases.json","selection_frozen.json","summary.csv",
           "NRMSE.csv","case_metrics.csv","all_profiles.pdf","early_profiles.pdf","validation.png","profiles.npz"]
    files.extend(str(p.relative_to(ROOT)) for p in (ROOT/"source").iterdir() if p.is_file())
    files.extend(f"data/{n}.npz" for n in read(ROOT/"data_manifest.json")["files"])
    files.extend(["baseline/training.csv","baseline/summary.json","baseline/update_12000.pkl"])
    files.extend(f"{n}/{f}" for n in (*ARMS,"combined") for f in ("method.json","summary.json","validation.csv","selected.pkl","final.pkl"))
    base.write(ROOT/"verification.json",dict(status="passed",checks=checks,chosen=chosen,
        outputs={f:base.sha(ROOT/f) for f in files},evaluation_seconds=time.monotonic()-started))
    # Preserve the compact source, checkpoints, manifests, report and plots. Large
    # reference and prediction arrays can be regenerated from the frozen scripts.
    compact=[f for f in files if not f.endswith(".npz")]
    with zipfile.ZipFile(ROOT/"continuation_bundle.zip","w",compression=zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
        for f in [*compact,"verification.json"]:
            archive.write(ROOT/f,f)
    with zipfile.ZipFile(ROOT/"continuation_bundle.zip") as archive:
        assert archive.testzip() is None
    print("Verified",checks,"validation choice",chosen,flush=True)


if __name__=="__main__":
    main()
