#!/usr/bin/env python3
"""Plot VISTA pilot aggregate results; no microdata required or exported."""
import argparse, hashlib, io, json, textwrap, traceback
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REGIONS = ['MELB - Inner','MELB - Middle','MELB - Outer','Geelong SA4']
LABELS = {'MELB - Inner':'Inner Melbourne','MELB - Middle':'Middle Melbourne','MELB - Outer':'Outer Melbourne','Geelong SA4':'Geelong', 'Professional Scientific and Technical Services':'Professional, scientific and technical services', 'Transport Postal and Warehousing':'Transport, postal and warehousing','Health Care and Social Assistance':'Health care and social assistance'}

def read(p,n):
    if p.is_dir(): return (p/n).read_bytes()
    with ZipFile(p) as z:
        if z.testzip() is not None: raise ValueError('Invalid ZIP: '+str(p))
        return z.read(n)

def sha(b): return hashlib.sha256(b).hexdigest()
def table(p,n): return pd.read_csv(io.BytesIO(read(p,n)))
def label(s): return LABELS.get(s,s)
def select(d,dim):
    d=d[d.dimension.eq(dim)].copy()
    if dim=='homesubregion_ASGS':
        return d.set_index('group').loc[REGIONS].reset_index()
    return d

def plot(d,x,lo,hi,title,xlabel,note,stem,out,sort=True,percent=False):
    d=d.dropna(subset=[x,lo,hi]).copy()
    if sort: d=d.sort_values(x,ascending=False)
    if d.empty or d.group.duplicated().any(): raise ValueError(stem+': empty or duplicate groups')
    if not np.isfinite(d[[x,lo,hi]].to_numpy()).all() or (d[lo]>d[hi]).any(): raise ValueError(stem+': invalid intervals')
    y=np.arange(len(d)); labels=[textwrap.fill(label(g),32) for g in d.group]
    fig,ax=plt.subplots(figsize=(9.5,max(4.1,2.25+.43*len(d))))
    fig.subplots_adjust(left=.36,right=.86,top=.88,bottom=.23 if len(d)<6 else .17)
    ax.hlines(y,d[lo],d[hi],color='0.45',linewidth=1.5,zorder=2)
    ax.scatter(d[x],y,color='0.08',s=30,zorder=3)
    for i,v in enumerate(d[x]):
        ax.text(1.025,i,f'{v:.1f}%' if percent else f'{v:.2f}',transform=ax.get_yaxis_transform(),va='center',fontsize=9)
    ax.set_yticks(y,labels); ax.invert_yaxis(); ax.set_ylim(len(d)-.5,-.5)
    ax.set_xlim(0,100 if percent else max(d[hi])*1.08)
    ax.set_xlabel(xlabel); ax.set_axisbelow(True); ax.grid(axis='x',color='0.9')
    ax.tick_params(axis='y',length=0); ax.spines[['top','right','left']].set_visible(False)
    fig.text(.04,.96,title,fontsize=15,fontweight='bold',va='top')
    fig.text(.04,.025,textwrap.fill(note,120),fontsize=8,color='0.3',va='bottom')
    for ext in ['png','pdf']: fig.savefig(out/(stem+'.'+ext),dpi=300,facecolor='white')
    plt.close(fig)
    d.to_csv(out/(stem+'_data.csv'),index=False)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--uncertainty',type=Path,required=True); p.add_argument('--price',type=Path,required=True)
    p.add_argument('--out',type=Path,default=Path('/mnt/E_202/Rozetta/results'))
    a=p.parse_args(); stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    out=a.out/('vista_figures_'+stamp); out.mkdir(parents=True)
    status=0; audit={}
    try:
        um=json.loads(read(a.uncertainty,'run_metadata.json')); pm=json.loads(read(a.price,'run_metadata.json'))
        ub=read(a.uncertainty,'journey_bootstrap_sensitivity.csv')
        assert um['status']==pm['status']=='completed'
        assert um==pm['upstream_metadata'] and sha(ub)==pm['aggregate_sha256']
        assert json.loads(read(a.uncertainty,'inputs.json'))==pm['upstream_hashes']
        j=pd.read_csv(io.BytesIO(ub)); w=table(a.uncertainty,'wfh_jackknife.csv'); f=table(a.price,'fuel_shock_benchmark.csv'); m=table(a.price,'main_scenario.csv')
        assert not f.duplicated(['dimension','group','litres_per_100km_assumed','shock_pct']).any()
        assert (f.groupby(['dimension','group']).size()==16).all()
        assert np.allclose(f.mean_extra_aud_per_journey,f.mean_driver_km*f.petrol_aud_per_l*f.litres_per_100km_assumed/100*f.shock_pct/100)
        pd.testing.assert_frame_equal(f[f.litres_per_100km_assumed.eq(8)&f.shock_pct.eq(30)].reset_index(drop=True),m.reset_index(drop=True))
        audit={'status':'completed','scenario_rows':len(f),'upstream_metadata_match':True,'input_hashes_match':True,'aggregate_hash_match':True,'scenario_formula_match':True,'uncertainty':um,'price':pm,'script_sha256':sha(Path(__file__).read_bytes())}
        plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'axes.linewidth':.7})
        j=j[j.metric.eq('car_user')&j.preliminary_screen_pass.eq(True)&j.coverage_pct.ge(90)]
        w=w[w.variable.eq('anywfh')&w.status.eq('ok')]
        boot='VISTA 2024/25, Greater Melbourne and Geelong. Journey weights; household-cluster bootstrap (2,000 draws), exploratory 95% percentile range, not a design-based confidence interval.'
        wnote='VISTA 2024/25, Greater Melbourne and Geelong. Employed persons with valid responses; person weights and 10 jackknife replicate weights. 95% confidence intervals.'
        cost='VISTA 2024/25; ACCC Melbourne annual petrol benchmark AUD 1.817/L. Assumed 8 L/100 km, fixed travel, +30% price. Mean over all eligible journeys, including zero driving distance. Exploratory bootstrap ranges.'
        plot(select(j,'anzsic1'),'estimate','bootstrap_p025','bootstrap_p975','1. Car use by industry','Share of commuting journeys (%)',boot,'01_car_use_industry',out,percent=True)
        plot(select(w,'anzsic1'),'estimate_pct','ci95_lower_pct','ci95_upper_pct','2. Working from home by industry','Employed respondents working from home in previous week (%)',wnote,'02_wfh_industry',out,percent=True)
        plot(select(j,'homesubregion_ASGS'),'estimate','bootstrap_p025','bootstrap_p975','3. Car use by residential region','Share of commuting journeys (%)',boot,'03_car_use_region',out,sort=False,percent=True)
        plot(select(m,'anzsic1'),'mean_extra_aud_per_journey','bootstrap_p025','bootstrap_p975','4. Exposure to a 30% fuel price increase by industry','Additional fuel cost per commuting journey (AUD)',cost,'04_fuel_shock_industry',out)
        plot(select(m,'homesubregion_ASGS'),'mean_extra_aud_per_journey','bootstrap_p025','bootstrap_p975','5. Exposure to a 30% fuel price increase by region','Additional fuel cost per commuting journey (AUD)',cost,'05_fuel_shock_region',out,sort=False)
        (out/'METHODS.txt').write_text('All eligible groups are plotted; small or unreliable domains omitted under the upstream exploratory screen (30 households, effective n >=20, relevant coverage >=90%). Car use includes drivers and passengers and is not evidence of forced dependence. WFH is person-level; commuting is journey-level. No annualisation, observed household fuel spending, causal productivity effects, or poverty classification. Price benchmark is shared across regions, not a measured Geelong price. Source: '+json.loads(read(a.price,'price_source.json'))['url']+'\n',encoding='utf-8')
        (out/'run.log').write_text('Five figures generated in PNG and PDF formats; source tables and lineage included.\n')
    except Exception:
        status=1; audit['status']='failed'; (out/'run.log').write_text(traceback.format_exc())
    finally:
        (out/'audit.json').write_text(json.dumps(audit,indent=2)); bundle=out.with_name(out.name+'_review.zip')
        with ZipFile(bundle,'w',ZIP_DEFLATED) as z:
            for f in sorted(out.iterdir()):
                if f.is_file(): z.write(f,f.name)
        with ZipFile(bundle) as z: assert z.testzip() is None
        print((out/'run.log').read_text()); print('RESULT ZIP:',bundle)
    return status

if __name__=='__main__': raise SystemExit(main())
