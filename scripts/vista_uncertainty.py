#!/usr/bin/env python3
"""VISTA pilot stage 2: uncertainty diagnostics, no row-level exports.
Official VISTA 2021-26 explanatory document sections 3.3.5 and 3.5.2:
https://opendata.transport.vic.gov.au/dataset/174fbf40-bef0-434a-8af0-891c7f3d2323/resource/928cf922-b37d-4111-b2fb-fde0838b8620/download/vista_2021_2026_explanatory_document-updated-2026.pdf
Person proportions use supplied jackknife weights. Journey household bootstrap
is an exploratory sensitivity analysis, NOT a survey-design confidence interval.
"""
import argparse
import contextlib
import hashlib
import json
import subprocess
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import numpy as np
import pandas as pd
from vista_pilot import read, num, check_key, link, avg, count, groups, income_group, stage_distances, MODES

DIMS = {"overall","anzsic1","homeregion_ASGS","homesubregion_ASGS","income_broad"}
def logistic(x):
    return 1/(1+np.exp(-x))
def logit(x):
    return np.log(x/(1-x))
def jackknife_prop(g, outcome, weights):
    # All 10 replicate weights required; zero replicate weights are valid.
    y = g[outcome].eq("Yes").to_numpy(float)
    w = g[weights].to_numpy(float)
    if not np.isfinite(w).all() or (w<0).any() or (w.sum(axis=0)<=0).any():
        return np.nan,np.nan,np.nan,"invalid_replicate_weights"
    estimates = y@w/w.sum(axis=0)
    if not ((estimates>0)&(estimates<1)).all():
        return np.nan,np.nan,np.nan,"boundary_proportion"
    l = logit(estimates)
    se = np.sqrt(0.9*np.sum((l[1:]-l[0])**2))
    return float(se),float(100*logistic(l[0]-2.26*se)),float(100*logistic(l[0]+2.26*se)),"ok"

def run(root,out,B):
    raw=root/"data/raw"
    hh,pp,jt=[read(raw/f) for f in ("households.csv","persons.csv","journey_to_work.csv")]
    for d,k,n in [(hh,["hhid"],"households"),(pp,["hhid","persid"],"persons"),(jt,["hhid","persid","jtwid"],"journeys")]:
        check_key(d,k,n)
    link(pp,hh,["hhid"],"persons to households")
    link(jt,pp,["hhid","persid"],"journeys to persons")
    hashes={f:hashlib.sha256((raw/f).read_bytes()).hexdigest() for f in ("households.csv","persons.csv","journey_to_work.csv")}
    (out/"inputs.json").write_text(json.dumps(hashes,indent=2))
    p=pp.merge(hh[["hhid","hhinc_group"]],on="hhid",validate="many_to_one")
    p["income_broad"]=p.hhinc_group.map(income_group)
    weights=["perspoststratweight"]+[f"perspoststratweight_GROUP_{i}" for i in range(1,11)]
    for c in weights: p[c]=num(p[c])
    p=p[p.anywork.eq("Yes") & p[weights[0]].gt(0)].copy()
    rows=[]
    for dim,label,g in groups(p):
        if dim not in DIMS: continue
        for outcome in ("anywfh","wfhtravday"):
            s=g[g[outcome].isin(["Yes","No"])]
            n=count(s,weights[0])
            coverage=100*s[weights[0]].sum()/g[weights[0]].sum()
            ok=n["preliminary_screen_pass"] and coverage>=90
            est=100*avg(s[outcome].eq("Yes"),s[weights[0]]) if ok else np.nan
            se,lo,hi,status=jackknife_prop(s,outcome,weights) if ok else (np.nan,np.nan,np.nan,"screen_failed")
            rows.append(dict(dimension=dim,group=label,variable=outcome,**n,coverage_pct=coverage,
                             estimate_pct=est,logit_se=se,ci95_lower_pct=lo,ci95_upper_pct=hi,status=status))
    pd.DataFrame(rows).to_csv(out/"wfh_jackknife.csv",index=False)
    d=jt.merge(pp[["hhid","persid","anywork","anzsic1"]],on=["hhid","persid"],validate="many_to_one").merge(hh[["hhid","hhinc_group"]],on="hhid",validate="many_to_one")
    d["income_broad"]=d.hhinc_group.map(income_group)
    for c in ("journey_weight","journey_distance","journey_travel_time"): d[c]=num(d[c])
    d["car_user"]=d.main_journey_mode.isin(["Vehicle Driver","Vehicle Passenger"]).astype(float)*100
    d["car_driver"]=d.main_journey_mode.eq("Vehicle Driver")
    d=d.join(stage_distances(d))
    d=d[d.anywork.eq("Yes") & d.main_journey_mode.isin(MODES) & d.journey_weight.gt(0)].copy()
    d["driver_km"]=d.driver_km.where(d.stage_valid & (~d.car_driver | d.has_driver_stage))
    rng=np.random.default_rng(20261205)
    rows=[]
    for dim,label,g in groups(d):
        if dim not in DIMS: continue
        for metric in ("car_user","journey_distance","journey_travel_time","driver_km"):
            s=g[g[metric].notna()].copy()
            n=count(s)
            coverage=100*s.journey_weight.sum()/g.journey_weight.sum()
            ok=n["preliminary_screen_pass"] and coverage>=90
            est=lo=hi=np.nan
            if ok:
                s["wy"]=s[metric]*s.journey_weight
                h=s.groupby("hhid")[["wy","journey_weight"]].sum().to_numpy(float)
                est=h[:,0].sum()/h[:,1].sum()
                # Resample household clusters within each domain, conditional on released weights.
                ids=rng.integers(0,len(h),size=(B,len(h)))
                sample=h[ids].sum(axis=1)
                lo,hi=np.quantile(sample[:,0]/sample[:,1],[.025,.975])
            rows.append(dict(dimension=dim,group=label,metric=metric,**n,coverage_pct=coverage,
                             estimate=est,bootstrap_p025=lo,bootstrap_p975=hi,
                             method="household_cluster_bootstrap_not_design_CI"))
    pd.DataFrame(rows).to_csv(out/"journey_bootstrap_sensitivity.csv",index=False)
    print("Completed",len(d),"eligible journeys; employed persons",len(p))
    print("Official person jackknife results and exploratory journey bootstrap saved.")

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--root",type=Path,default=Path("/mnt/E_202/Rozetta"))
    ap.add_argument("--bootstrap",type=int,default=2000)
    a=ap.parse_args()
    if not 200<=a.bootstrap<=10000: ap.error("bootstrap must be 200-10000")
    stamp=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out=a.root/"results"/("vista_uncertainty_"+stamp)
    out.mkdir(parents=True)
    status=0
    try:
        with (out/"run.log").open("w") as f, contextlib.redirect_stdout(f), contextlib.redirect_stderr(f):
            try: run(a.root,out,a.bootstrap)
            except Exception:
                traceback.print_exc()
                status=1
    finally:
        try: commit=subprocess.check_output(["git","-C",str(Path(__file__).parent),"rev-parse","HEAD"],text=True).strip()
        except Exception: commit="unknown"
        (out/"run_metadata.json").write_text(json.dumps(dict(commit=commit,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),status="failed" if status else "completed",bootstrap=a.bootstrap,seed=20261205,timestamp_utc=stamp,pandas=pd.__version__,numpy=np.__version__),indent=2))
        (out/"METHODS.txt").write_text(__doc__+"\nAll days combined. WFH denominators: employed persons with valid Yes/No; 90% weighted coverage screen. Jackknife logit variance = 0.9 sum of squared replicate deviations from full logit; multiplier 2.26. Boundary estimates not assigned intervals. Journey bootstrap is conditional on observed weights, does not reproduce mesh-block sampling or calibration. No causal claims or microdata exports.\n")
        bundle=out.with_name(out.name+"_review.zip")
        with ZipFile(bundle,"w",ZIP_DEFLATED) as z:
            for f in sorted(out.iterdir()):
                if f.is_file(): z.write(f,f.name)
        with ZipFile(bundle) as z: assert z.testzip() is None
        print((out/"run.log").read_text())
        print("RESULT ZIP:",bundle)
    return status

if __name__=="__main__":
    sys.exit(main())
