#!/usr/bin/env python3
"""Rozetta VISTA pilot: reproducible commute summaries and illustrative fuel scenarios.
No raw microdata are included in the review ZIP or committed to GitHub.
Sources:
https://opendata.transport.vic.gov.au/dataset/victorian-integrated-survey-of-travel-and-activity-vista
https://opendata.transport.vic.gov.au/dataset/victorian-integrated-survey-of-travel-and-activity-vista/resource/780de9c1-0e12-4f6f-93d4-a1d0e3c8d0cc
"""
import argparse
import hashlib
import json
import platform
import re
import subprocess
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import numpy as np
import pandas as pd

MODES = set("Vehicle Driver|Vehicle Passenger|Motorcycle|Walking|Bicycle|Taxi|Train|Tram|School Bus|Public Bus|Plane|Other|Mobility Scooter|Rideshare Service|e-Scooter|Running/jogging".split("|"))
EMPTY = {"", "NA", "N/A", "Not applicable"}
FILES = {"hh": "households.csv", "pp": "persons.csv", "jt": "journey_to_work.csv", "tr": "trips.csv"}

def read(path):
    d = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    d.columns = d.columns.str.strip()
    return d.apply(lambda x: x.str.strip())

def num(s):
    x = pd.to_numeric(s, errors="coerce")
    return x.where(np.isfinite(x) & x.ge(0))

def check_key(d, k, name):
    if d[k].isin(EMPTY).any(axis=1).any() or d.duplicated(k).any():
        raise ValueError("Missing or duplicate key: " + name)
    print(name, "rows", len(d), "unique key OK")

def link(c, p, keys, name):
    x = c[keys].merge(p[keys], on=keys, how="left", validate="many_to_one", indicator=True)
    n = int(x["_merge"].ne("both").sum())
    print(name, "unmatched", n)
    if n:
        raise ValueError("Broken link: " + name)

def avg(x, w):
    x = pd.to_numeric(x, errors="coerce").astype(float)
    w = pd.to_numeric(w, errors="coerce").astype(float)
    ok = np.isfinite(x) & np.isfinite(w) & (w > 0)
    return float(np.average(x[ok], weights=w[ok])) if ok.any() else np.nan

def count(g, weight="journey_weight"):
    w = g[weight].astype(float)
    n = len(g)
    h = g.hhid.nunique()
    ess = float(w.sum()**2 / (w**2).sum()) if n else 0.
    return dict(n_records=n, n_households=h, effective_n=ess,
                preliminary_screen_pass=bool(h >= 30 and ess >= 20))

def income_group(x):
    # Household gross income bands, not equivalised income or poverty.
    m = re.match(r"^\$([\d,]+)", x)
    if not m:
        return "Unclassified"
    lo = int(m.group(1).replace(",", ""))
    if lo < 1000:
        return "Below $1,000/week"
    if lo < 2000:
        return "$1,000-$1,999/week"
    if lo < 4000:
        return "$2,000-$3,999/week"
    return "$4,000+/week"

def groups(a, weight="journey_weight"):
    yield "overall", "All", a
    for dim in ["anzsic1", "homeregion_ASGS", "homesubregion_ASGS", "income_broad", "hhinc_group"]:
        if dim in a:
            for label, g in a.groupby(dim, dropna=False, sort=True):
                yield dim, str(label) or "Unclassified", g

def stage_distances(d):
    # VISTA stage distances are network-distance estimates in km.
    # Require identified modes, numeric distances on all used stages, and
    # agreement with reported journey distance (rounding tolerance).
    modes = d[[f"mainmode_desc_{i:02}" for i in range(1,16)]].copy()
    km = d[[f"vistadist_{i:02}" for i in range(1,16)]].apply(num)
    km.columns = modes.columns
    active = ~modes.isin(EMPTY)
    recognised = modes.isin(MODES)
    driver = modes.eq("Vehicle Driver")
    total = km.where(active, 0).sum(axis=1, min_count=1)
    driver_km = km.where(driver, 0).sum(axis=1, min_count=1)
    known = active.any(axis=1) & (~active | recognised).all(axis=1) & (~active | km.notna()).all(axis=1)
    residual = (total - d.journey_distance).abs()
    consistent = d.journey_distance.notna() & residual.le(np.maximum(0.5, 0.05*d.journey_distance))
    valid = known & consistent
    return pd.DataFrame(dict(stage_mode_distance_complete=known,
                             stage_sum_consistent=consistent,
                             stage_valid=valid,
                             driver_km=driver_km.where(valid),
                             stage_total_km=total.where(known),
                             stage_residual_km=residual.where(known),
                             has_driver_stage=driver.any(axis=1)), index=d.index)

def main(args, out):
    raw = args.root / "data/raw"
    data = {k: read(raw / v) for k,v in FILES.items()}
    hh, pp, jt, tr = (data[k] for k in ["hh","pp","jt","tr"])
    manifest = {v: {"rows":len(data[k]),"columns":len(data[k].columns),
                    "sha256":hashlib.sha256((raw/v).read_bytes()).hexdigest()}
                for k,v in FILES.items()}
    (out/"inputs.json").write_text(json.dumps(manifest, indent=2))
    for d,k,n in [(hh,["hhid"],"households"),(pp,["hhid","persid"],"persons"),
                  (jt,["hhid","persid","jtwid"],"journeys"),(tr,["hhid","persid","tripid"],"trips")]:
        check_key(d,k,n)
    link(pp,hh,["hhid"],"persons -> households")
    link(jt,pp,["hhid","persid"],"journeys -> persons")
    link(tr,pp,["hhid","persid"],"trips -> persons")
    cat = []
    for name,d,cols in [
        ("households",hh,["hhinc_group","homeregion_ASGS","homesubregion_ASGS"]),
        ("persons",pp,["anywork","anywfh","wfhtravday","anzsic1","persinc"]),
        ("journeys",jt,["main_journey_mode","start_loc","end_loc","dayType"]),
        ("trips",tr,["linkmode","trippurp","dayType"])]:
        for c in cols:
            for value,n in d[c].value_counts(dropna=False).items():
                cat.append((name,c,value,n))
    pd.DataFrame(cat,columns=["table","variable","value","n"]).to_csv(out/"categories.csv",index=False)
    person_cols = ["hhid","persid","anywork","anzsic1","anzsco1","anywfh","wfhtravday","persinc"]
    hh_cols = ["hhid","hhinc_group","hhsize","totalvehs","homelga"]
    d = jt.merge(pp[person_cols],on=["hhid","persid"],validate="many_to_one").merge(hh[hh_cols],on="hhid",validate="many_to_one")
    assert len(d)==len(jt)
    for c in ["journey_distance","journey_travel_time","journey_elapsed_time","journey_weight"]:
        d[c] = num(d[c])
    d["income_broad"] = d.hhinc_group.map(income_group)
    d["valid_mode"] = d.main_journey_mode.isin(MODES)
    d["valid_weight"] = d.journey_weight.gt(0)
    d["employed"] = d.anywork.eq("Yes")
    d["car_driver"] = d.main_journey_mode.eq("Vehicle Driver")
    d["car_user"] = d.main_journey_mode.isin(["Vehicle Driver","Vehicle Passenger"])
    d["public_transport"] = d.main_journey_mode.isin(["Train","Tram","Public Bus","School Bus"])
    d["active_transport"] = d.main_journey_mode.isin(["Walking","Bicycle","Running/jogging"])
    d = d.join(stage_distances(d))
    a = d[d.valid_mode & d.valid_weight & d.employed].copy()
    if a.empty:
        raise ValueError("No eligible journeys; inspect categories.csv")
    audit = dict(total_journeys=len(d), eligible_journeys=len(a),
                 invalid_mode=int((~d.valid_mode).sum()), invalid_weight=int((~d.valid_weight).sum()),
                 not_employed_yes=int((~d.employed).sum()),
                 distinct_people=int(a[["hhid","persid"]].drop_duplicates().shape[0]),
                 distinct_households=int(a.hhid.nunique()),
                 stage_valid=int(a.stage_valid.sum()),
                 driver_main_mode_without_valid_driver_stage=int((a.car_driver & (~a.stage_valid | ~a.has_driver_stage)).sum()),
                 distance_missing=int(a.journey_distance.isna().sum()),
                 distance_summary=a.journey_distance.describe().to_dict(),
                 stage_residual_summary=a.stage_residual_km.describe().to_dict())
    (out/"audit.json").write_text(json.dumps(audit,indent=2))
    print(json.dumps(audit,indent=2))
    a["driver_stage_usable"] = a.stage_valid & (~a.car_driver | a.has_driver_stage)
    desc, exposure, scenarios = [], [], []
    for dim,label,g in groups(a):
        w = g.journey_weight
        n = count(g)
        r = {"dimension":dim,"group":label,**n}
        for c in ["car_driver","car_user","public_transport","active_transport"]:
            r[c+"_pct"] = 100*avg(g[c],w) if n["preliminary_screen_pass"] else np.nan
        for c in ["journey_distance","journey_travel_time"]:
            r["mean_"+c] = avg(g[c],w) if n["preliminary_screen_pass"] else np.nan
            r[c+"_valid_n"] = int(g[c].notna().sum())
        desc.append(r)
        s = g[g.driver_stage_usable].copy()
        sw = s.journey_weight
        drivers = s[s.driver_km.gt(0)]
        ns = count(s)
        nd = count(drivers)
        coverage = 100*float(sw.sum()/w.sum())
        eligible = n["preliminary_screen_pass"] and ns["preliminary_screen_pass"] and coverage >= 90
        de = eligible and nd["preliminary_screen_pass"]
        e = {"dimension":dim,"group":label,**n,"stage_valid_n":len(s),
             "stage_valid_weight_pct":coverage,"driver_n":len(drivers),
             "driver_households":nd["n_households"],"driver_effective_n":nd["effective_n"],
             "scenario_screen_pass":eligible,
             "mean_driver_km_all_journeys":avg(s.driver_km,sw) if eligible else np.nan,
             "mean_driver_km_positive_driver_journeys":avg(drivers.driver_km,drivers.journey_weight) if de else np.nan}
        exposure.append(e)
        # Counterfactual: same driving distance, petrol vehicle efficiency
        # for every driver stage; not observed fleet mix or actual spending.
        for efficiency in args.efficiencies:
            for shock in [0,10,20,30,50]:
                row = {"dimension":dim,"group":label,"valid_stage_weight_pct":coverage,
                       "scenario_screen_pass":eligible,"petrol_aud_per_l_assumed":args.petrol,
                       "litres_per_100km_assumed":efficiency,"shock_pct":shock}
                cost = s.driver_km*efficiency/100*args.petrol
                dc = drivers.driver_km*efficiency/100*args.petrol
                row["mean_extra_aud_per_journey"] = avg(cost*shock/100,sw) if eligible else np.nan
                row["mean_extra_aud_per_driver_journey"] = avg(dc*shock/100,drivers.journey_weight) if de else np.nan
                row["mean_base_aud_per_journey"] = avg(cost,sw) if eligible else np.nan
                row["mean_shocked_aud_per_journey"] = avg(cost*(1+shock/100),sw) if eligible else np.nan
                scenarios.append(row)
    pd.DataFrame(desc).to_csv(out/"commuting_summary.csv",index=False)
    pd.DataFrame(exposure).to_csv(out/"driver_distance_exposure.csv",index=False)
    pd.DataFrame(scenarios).to_csv(out/"illustrative_fuel_shocks.csv",index=False)
    # WFH is a person-level outcome; do not use journey weights.
    p = pp.merge(hh[["hhid","hhinc_group"]],on="hhid",validate="many_to_one")
    p["income_broad"] = p.hhinc_group.map(income_group)
    p["perspoststratweight"] = num(p.perspoststratweight)
    p = p[p.anywork.eq("Yes") & p.perspoststratweight.gt(0)].copy()
    wfh = []
    for dim,label,g in groups(p):
        for c in ["anywfh","wfhtravday"]:
            s = g[g[c].isin(["Yes","No"])]
            n = count(s,"perspoststratweight")
            w = s.perspoststratweight
            coverage = 100*float(w.sum()/g.perspoststratweight.sum())
            ok = n["preliminary_screen_pass"] and coverage >= 90
            wfh.append({"dimension":dim,"group":label,"variable":c,**n,
                        "valid_weight_pct":coverage,"pct_yes":100*avg(s[c].eq("Yes"),w) if ok else np.nan})
    pd.DataFrame(wfh).to_csv(out/"work_from_home.csv",index=False)
    # Keep row-level merged data only on the server, never in the review archive.
    proc = args.root/"data/processed"
    proc.mkdir(parents=True,exist_ok=True)
    d.to_csv(proc/("vista_commuting_"+out.name+".csv"),index=False)
    print("Done. Review aggregate tables in",out)

def cli():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root",type=Path,default=Path("/mnt/E_202/Rozetta"))
    ap.add_argument("--petrol",type=float,default=1.9,help="Illustrative AUD/L; not a measured price")
    ap.add_argument("--efficiencies",type=float,nargs="+",default=[6,8,10,12])
    args=ap.parse_args()
    if args.petrol<=0 or any(x<=0 for x in args.efficiencies):
        ap.error("Price and efficiencies must be positive")
    stamp=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out=args.root/"results"/("vista_pilot_"+stamp)
    out.mkdir(parents=True,exist_ok=False)
    try:
        commit=subprocess.check_output(["git","-C",str(Path(__file__).resolve().parent),"rev-parse","HEAD"],text=True,stderr=subprocess.DEVNULL).strip()
    except Exception:
        commit="unknown"
    meta=dict(commit=commit, script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              python=platform.python_version(), pandas=pd.__version__, numpy=np.__version__,
              timestamp_utc=stamp, petrol_assumed=args.petrol, efficiencies_assumed=args.efficiencies,
              status="running")
    status=0
    try:
        import contextlib
        with (out/"run.log").open("w") as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            try:
                main(args,out)
            except Exception:
                traceback.print_exc()
                status=1
    finally:
        meta["status"]="failed" if status else "completed"
        (out/"run_metadata.json").write_text(json.dumps(meta,indent=2))
        (out/"METHODS.txt").write_text(
            "VISTA 2024-25. Journey-weighted commute estimates, not person prevalence. "
            "Person weights for WFH. Car use is not forced car dependence. "
            "Screen: at least 30 distinct households and Kish effective n >=20; not official VISTA rules or confidence intervals. "
            "Stage-cost estimates use observed driver stage distances in km only after stage checks and >=90% weighted coverage. "
            "Hypothetical petrol price, efficiency and fixed travel behaviour; no actual fuel spending, no annualisation, no EV adoption assumption. "
            "Passenger fuel cost allocation is not estimated. Household income bands are gross and not equivalised. "
            "No VTU or causal estimates. Survey-design uncertainty still requires validated variance methods. "
            "See categories.csv and audit.json for exclusions. Raw and merged microdata excluded.\n")
        bundle=out.with_name(out.name+"_review.zip")
        with ZipFile(bundle,"w",compression=ZIP_DEFLATED) as z:
            for f in sorted(out.iterdir()):
                if f.is_file():
                    z.write(f,arcname=f.name)
        with ZipFile(bundle) as z:
            assert z.testzip() is None
        print((out/"run.log").read_text())
        print("RESULT ZIP:",bundle)
        print("SHA256:",hashlib.sha256(bundle.read_bytes()).hexdigest())
    return status

if __name__=="__main__":
    sys.exit(cli())
