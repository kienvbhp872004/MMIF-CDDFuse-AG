import numpy as np, sys
from pathlib import Path
from PIL import Image
R=Path(__file__).resolve().parents[3]; T=R/'data/test_split'; O=R/'results_v2/_rerun_2026-07'
rd=lambda p,s=None:np.asarray(Image.open(p).convert('L') if s is None or Image.open(p).size==s else Image.open(p).convert('L').resize(s,Image.BICUBIC),np.float64)
src={m:{p.name:(rd(p),rd(T/f'{m}-MRI/{m}/{p.name}')) for p in (T/f'{m}-MRI/MRI').glob('*.png') if p.name not in ('21014.png','28011.png')} for m in ('CT','PET','SPECT')}
import csv
z={r['model']:float(r['z_TB']) for r in csv.DictReader(l for l in open(R/'results_v2/phase2/zscore_8metric.csv',encoding='utf-8') if not l.startswith('#'))}
rows=[]
for d in sorted(p for p in O.iterdir() if p.is_dir()):
    out={}; 
    for m in src:
        q=[];bone=[]
        for n,(A,B) in src[m].items():
            c=[d/m/'Fusion'/n,d/'Fusion'/n,R/'results_v2'/d.name/m/'Fusion'/n,R/'results_v2'/d.name/'Fusion'/n]; f=next((x for x in c if x.exists()),None)
            if f is None: continue
            X=rd(f,(A.shape[1],A.shape[0])); k=B>10; a,b,x=A[k]-A[k].mean(),B[k]-B[k].mean(),X[k]-X[k].mean()
            r1=x-a*(a@x)/(a@a+1e-9); S=np.stack([a,b],1); w=np.linalg.lstsq(S,x,rcond=None)[0]; r2=x-S@w
            q.append((max(w[1],0)/(max(w[0],0)+max(w[1],0)+1e-9),w[1])); 
            if m=='CT' and (B>=200).sum()>200: bone.append(X[B>=200].mean()/B[B>=200].mean())
        if q: out[m]=(100*np.mean([i[0] for i in q]),np.mean([i[1] for i in q]),len(q)); 
        if bone: out['bone']=100*np.mean(bone)
    if len([m for m in src if m in out])==3: rows.append((d.name,out))
rows.sort(key=lambda r:-(r[1]['PET'][0]+r[1]['SPECT'][0]))
print(f"{'model':30s} bone%  CT share  PET share  SPECT share   (raw slope b on source: CT/PET/SPECT)   n        z8")
for n,o in rows: print(f"{n:30s} {o['bone']:4.0f}   {o['CT'][0]:5.0f}%   {o['PET'][0]:6.0f}%   {o['SPECT'][0]:7.0f}%      {o['CT'][1]:+.2f}/{o['PET'][1]:+.2f}/{o['SPECT'][1]:+.2f}              {o['CT'][2]}/{o['PET'][2]}/{o['SPECT'][2]}  {z.get(n,float('nan')):+.2f}")
