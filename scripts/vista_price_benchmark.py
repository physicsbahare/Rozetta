#!/usr/bin/env python3
"""Convert validated VISTA driver-distance results to historical-price scenarios.
No microdata are read. The Melbourne FY2024/25 regular petrol price (AUD 1.817/L)
is a common benchmark for comparisons, not a local price for Geelong or a
household's actual expenditure. ACCC June quarter 2025, Appendix E, p.41 fn55.
"""
import argparse
import hashlib
import json
import subprocess
import traceback
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import numpy as np
import pandas as pd

SOURCE = "https://www.accc.gov.au/system/files/australian-petroleum-market-report-june-2025.pdf#page=45"
PRICE = 1.817

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path("/mnt/E_202/Rozetta"))
    ap.add_argument("--uncertainty-run", type=Path, required=True)
    a = ap.parse_args()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out = a.root / "results" / ("vista_price_benchmark_" + stamp)
    out.mkdir(parents=True, exist_ok=False)
    status = 0
    metadata = {"timestamp_utc": stamp, "status": "running"}
    try:
        source = a.uncertainty_run
        meta = json.loads((source/"run_metadata.json").read_text())
        if meta.get("status") != "completed":
            raise ValueError("Input uncertainty run was not completed")
        metadata["upstream_run"] = source.name
        metadata["upstream_metadata"] = meta
        metadata["upstream_hashes"] = json.loads((source/"inputs.json").read_text())
        p = source/"journey_bootstrap_sensitivity.csv"
        metadata["aggregate_sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()
        d = pd.read_csv(p)
        d = d[d.metric.eq("driver_km")].copy()
        if d.duplicated(["dimension","group"]).any() or d.empty:
            raise ValueError("Invalid input domain keys")
        d = d[d.preliminary_screen_pass.eq(True) & d.coverage_pct.ge(90)].dropna(
            subset=["estimate","bootstrap_p025","bootstrap_p975"])
        if d.empty or not np.isfinite(d[["estimate","bootstrap_p025","bootstrap_p975"]]).all().all():
            raise ValueError("Invalid distance statistics")
        if (d.bootstrap_p025.lt(0)|d.bootstrap_p975.lt(d.bootstrap_p025)|d.estimate.lt(0)).any():
            raise ValueError("Invalid distance statistics")
        rows = []
        for r in d.itertuples():
            for efficiency in [6,8,10,12]:
                for shock in [10,20,30,50]:
                    factor = PRICE*efficiency/100*shock/100
                    rows.append(dict(dimension=r.dimension,group=r.group,n_journeys=r.n_records,
                        n_households=r.n_households,effective_n=r.effective_n,
                        coverage_pct=r.coverage_pct,petrol_aud_per_l=PRICE,
                        litres_per_100km_assumed=efficiency,shock_pct=shock,
                        mean_driver_km=r.estimate,
                        mean_extra_aud_per_journey=r.estimate*factor,
                        bootstrap_p025=r.bootstrap_p025*factor,
                        bootstrap_p975=r.bootstrap_p975*factor))
        df = pd.DataFrame(rows)
        df.to_csv(out/"fuel_shock_benchmark.csv",index=False)
        selected = df[df.litres_per_100km_assumed.eq(8)&df.shock_pct.eq(30)]
        selected.to_csv(out/"main_scenario.csv",index=False)
        (out/"price_source.json").write_text(json.dumps(dict(
            regular_unleaded_aud_per_l=PRICE, period="2024-07-01 to 2025-06-30",
            geography="Melbourne", report="ACCC Report on the Australian petroleum market, June quarter 2025",
            published="September 2025", location="Appendix E, printed p.41, footnote 55",
            url=SOURCE, use="common benchmark across domains, including Geelong; not local price matching"),indent=2))
        (out/"METHODS.txt").write_text(__doc__+"\nCost = driver distance x assumed litres per km x benchmark price x proportional shock. Includes zero driver distance journeys; no annualisation, actual vehicle mix or behaviour response. Bootstrap bounds transform distance bounds conditional on fixed assumptions; not design-based confidence intervals. No causal, poverty or industrial productivity estimates.\n")
        (out/"run.log").write_text("Completed "+str(len(df))+" scenarios.\n"+selected.to_string(index=False)+"\n")
    except Exception:
        status = 1
        (out/"run.log").write_text(traceback.format_exc())
    finally:
        try:
            metadata["commit"] = subprocess.check_output(["git","-C",str(Path(__file__).resolve().parent),"rev-parse","HEAD"],text=True).strip()
        except Exception:
            metadata["commit"]="unknown"
        metadata["script_sha256"]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        metadata["status"]="failed" if status else "completed"
        (out/"run_metadata.json").write_text(json.dumps(metadata,indent=2))
        bundle=out.with_name(out.name+"_review.zip")
        with ZipFile(bundle,"w",ZIP_DEFLATED) as z:
            for f in sorted(out.iterdir()):
                if f.is_file(): z.write(f,f.name)
        with ZipFile(bundle) as z:
            assert z.testzip() is None
        print((out/"run.log").read_text())
        print("RESULT ZIP:",bundle)
    return status

if __name__=="__main__":
    raise SystemExit(main())
