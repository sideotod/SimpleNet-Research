from pathlib import Path as P
import csv,json,statistics as st,os
out=__import__('io').StringIO();w=csv.writer(out)
w.writerow(['run','class','file','log','epochs','I','P','PRO','AP','AP21_40','collapse_peak_drop_gt5','train_sec','peak_MiB'])
for root in ['MVTecAD_Results/simplenet_mvtec_paper','MVTecAD_Results/simplenet_mvtec_srs','MVTecAD2_Results/simplenet_mvtec2','MVTecAD2_Results/srs_gd_mvtec2']:
 b=P('results')/root
 for r in sorted(b.glob('*/models/0/*/training_stats.json')):
  run=r.relative_to(b).parts[0];c=r.parent.name
  if run not in ('baseline','res288','run_paper') and 'paper' in root:continue
  log='logs/'+dict(run_paper='train_paper',baseline='baseline',res288='res288').get(run,'final/'+run)+'.log'
  if 'AD2' in root:log='logs/ad2.log' if run=='baseline' else str(next(P('logs/ad2_final').glob('AD2_'+run+'_*.log')))
  assert P(log).stat().st_size>0
  j=json.loads(r.read_text());a=j['history'];assert len(a)==40
  scores=[x['i_auroc'] for x in a]
  w.writerow([root+'/'+run,c,r,log,len(a),*[100*a[-1][k] for k in ['i_auroc','p_auroc','pro','pixel_ap']],100*st.mean(x['pixel_ap'] for x in a[20:]),sum(max(scores[:i+1])-v>.05 for i,v in enumerate(scores)),sum(x['train_time_sec'] for x in a),max(x['peak_train_vram_mib'] for x in a)])
assert out.getvalue().splitlines()==P("SOURCES.csv").read_text().splitlines(), "source mismatch"
rows=list(csv.reader(open('SOURCES.csv')))[1:]
for tag in ('paper/baseline','paper/run_paper','paper/res288','srs/GD_','srs/GDr288_','srs/S0_','mvtec2/baseline','mvtec2/GD_'):
 a=[r for r in rows if tag in r[0]]
 print(tag,len(a),*[round(st.mean(float(r[k]) for r in a),3) for k in range(5,10)],sum(int(r[10]) for r in a),round(sum(float(r[11]) for r in a)/3600,2),round(max(float(r[12]) for r in a)))
