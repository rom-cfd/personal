"""Recreate published reference data with pinned Cantera mechanism."""
from common import *
import cantera as ct


def integrate(case,full):
    gas=ct.Solution(str(SOURCE/"mechanism.yaml"))
    gas.TP=case["T0"],ct.one_atm
    gas.set_equivalence_ratio(case["phi"],"H2","O2:1,N2:3.76")
    reactor=ct.IdealGasConstPressureReactor(gas,clone=False)
    sim=ct.ReactorNet([reactor])
    sim.rtol,sim.atol=1e-10,1e-20
    profile=np.empty((5001,gas.n_species+1))
    profile[0]=np.r_[gas.T,gas.Y]
    for index in range(1,len(profile)):
        sim.advance(index*DT)
        profile[index]=np.r_[gas.T,gas.Y]
    assert np.min(profile[:,1:])>=-1e-14
    profile[:,1:]=np.maximum(profile[:,1:],0.)
    return profile if full else profile[:,REP]


def main():
    for path,data in ((SOURCE/"mechanism.yaml",ORIGINAL["mechanism_sha256"]),):
        assert base.sha(path)==data
    cases=base.cases_for(CFG)
    used={(c["T0"],c["phi"]) for c in cases}
    rng=np.random.default_rng(SEED)
    additions=[]
    for kind,count in (("val_extrapolation",12),("new_interpolation",32),("new_extrapolation",32)):
        for i in range(count):
            T0=float(rng.uniform(1020,1200))
            phi=float(rng.uniform(.8,1.2) if kind=="new_interpolation" else
                      rng.uniform(.6,.8) if i<count//2 else rng.uniform(1.2,1.3))
            assert (T0,phi) not in used
            used.add((T0,phi))
            additions.append(dict(case_id=10000+len(additions),split=kind,T0=T0,phi=phi))
    cases+=additions
    (ROOT/"data").mkdir(exist_ok=False)
    files={}
    for name in (*ORIGINAL["splits"],"val_extrapolation","new_interpolation","new_extrapolation"):
        states=np.asarray([integrate(c,name in ORIGINAL["splits"]) for c in cases if c["split"]==name])
        path=ROOT/"data"/f"{name}.npz"
        np.savez_compressed(path,states=states)
        digest=base.sha(path)
        record=dict(sha256=digest,cases=len(states))
        if name in ORIGINAL["splits"]:
            record["matches_original_published_bytes"]=bool(digest==ORIGINAL["splits"][name]["sha256"])
        files[name]=record
        if name=="train":
            root=states[:,:,REP]**.2
            np.testing.assert_allclose(root.min(axis=(0,1)),LO,rtol=1e-12,atol=1e-13)
            np.testing.assert_allclose(root.max(axis=(0,1))-LO,SPAN,rtol=1e-10,atol=1e-12)
        print(name,record,flush=True)
    base.write(ROOT/"cases.json",cases)
    base.write(ROOT/"data_manifest.json",dict(status="passed",files=files,
        cases_sha256=base.sha(ROOT/"cases.json"), source_commit="528dae2b101a48ec89b6427cda471858bbbdbc8e",
        mechanism_sha256=base.sha(SOURCE/"mechanism.yaml"),cantera_version=ct.__version__,
        jax_version=jax.__version__,recreated_references=True))
    base.write(ROOT/"plan.json",dict(status="frozen_before_training",
        restoration="original seed and frozen 2023 source to 5000; observed LR transition to 9000; previously described early-focused teacher training to 11000 and positive-layer continuation to 12000",
        evaluation="24 validation (12 interp+12 extrap); fresh heldout 64; author-grid historical 15",
        probe_training="1500 equal updates at 1e-4 from regenerated 12000 checkpoint; control, AMORE-inspired adaptive loss, log penalty and zero-time identity separately; combine top two noncontrol by validation before test",
        hypothesis="fixed 20us inference and normalized fifth-root output, shared positive-output layer; compare physical H/H2O relative sensitivity and boundary continuity",
        source_hashes={p.name:base.sha(p) for p in SOURCE.iterdir() if p.is_file()}))


if __name__=="__main__":
    main()
