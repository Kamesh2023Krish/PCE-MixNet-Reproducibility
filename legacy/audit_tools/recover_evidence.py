"""Read existing saved files only. No notebook execution, fitting, prediction or new experiments.
Usage: python recover_evidence.py MANUSCRIPT NOTEBOOK OUTPUT_DIR
Requires pandas, scipy, python-docx. Figure values were manually transcribed from Step18 Figure 2.
"""
import sys, json, re, hashlib
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.stats import t
from docx import Document
man, nb, dest=map(Path,sys.argv[1:4]);dest.mkdir(parents=True,exist_ok=True)
d=Document(man); n=json.loads(nb.read_text()); cells=n['cells']
def stream(i):return ''.join(''.join(o.get('text',[])) for o in cells[i].get('outputs',[]))
names=['Random Forest','XGBoost','LightGBM','KNN','MLP','Contrastive Ensemble']
metrics=['accuracy','precision','recall','f1','roc_auc']
def cm_metrics(c):
 tn,fp,fn,tp=c;return [(tn+tp)/sum(c),tp/(tp+fp),tp/(tp+fn),2*tp/(2*tp+fp+fn)]
# Recover printed notebook test output and transcribed manuscript Figure 2.
matches=re.findall(r'(Random Forest|XGBoost|LightGBM|KNN|MLP|Contrastive Ensemble) Evaluation:\s*\[\[\s*(\d+)\s+(\d+)\]\s*\[\s*(\d+)\s+(\d+)\]\].*?ROC AUC Score: ([\d.]+)',stream(0),re.S)
assert len(matches)==6
notebook={m[0]:([int(x) for x in m[1:5]],float(m[5])) for m in matches}
fig=dict(zip(names,[[277,16,19,188],[278,15,12,195],[278,15,12,195],[241,52,50,157],[281,12,12,195],[285,8,8,199]]))
t3={name:[float(c.text)/100 for c in row.cells[1:5]]+[float(row.cells[5].text)] for name,row in zip(names,d.tables[2].rows[1:])}
rows=[]
for name in names:
 for src,c,auc in [('notebook_cell_0',*notebook[name]),('manuscript_figure_2',fig[name],None)]:
  vals=cm_metrics(c)+[auc];rows.append(dict(model=name,source=src,TN=c[0],FP=c[1],FN=c[2],TP=c[3],n=sum(c),negative_support=c[0]+c[1],positive_support=c[2]+c[3],**dict(zip(metrics,vals))))
hold=pd.DataFrame(rows);hold.to_csv(dest/'confusion_matrix_metrics.csv',index=False,float_format='%.8f')
comp=[]
for name in names:
 for metric,m in zip(metrics,t3[name]):
  a=hold[(hold.model==name)&(hold.source=='notebook_cell_0')][metric].iloc[0];b=hold[(hold.model==name)&(hold.source=='manuscript_figure_2')][metric].iloc[0]
  comp.append(dict(model=name,metric=metric,manuscript_table3=m,notebook_cell0=a,figure2=b,notebook_minus_manuscript=a-m,figure_minus_manuscript=b-m))
pd.DataFrame(comp).to_csv(dest/'table3_comparison.csv',index=False,float_format='%.8f')
# Parse both blocks of the printed pandas table (six-decimal display precision).
s=stream(15)
p=r'^\s*(\d+)\s+(Random Forest|XGBoost|LightGBM|KNN|MLP|Contrastive Ensemble)\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*$'
f=re.findall(p,s,re.M); auc=dict((int(i),float(v)) for i,v in re.findall(r'^\s*(\d+)\s+([\d.]+)\s*$',s,re.M))
assert len(f)==len(auc)==30
fold=pd.DataFrame([dict(model=m,fold=int(k),accuracy=float(a),precision=float(p),recall=float(r),f1=float(f1),roc_auc=auc[int(i)]) for i,m,k,a,p,r,f1 in f])
assert fold.groupby('model').fold.nunique().eq(5).all()
fold.to_csv(dest/'recovered_cv_folds.csv',index=False,float_format='%.6f')
summ=fold.groupby('model',sort=False)[metrics].agg(['mean','std']);summ.columns=['_'.join(x) for x in summ.columns];summ.to_csv(dest/'recovered_cv_summary.csv',float_format='%.8f')
cvcompare=[]
for name,row in zip(names,d.tables[6].rows[1:]):
 for col,cell in zip(['accuracy_mean','accuracy_std','roc_auc_mean','roc_auc_std'],row.cells[1:]):
  v=float(cell.text); a=summ.loc[name,col];cvcompare.append(dict(model=name,statistic=col,manuscript_table7=v,recovered=a,recovered_rounded_2dp=round(a,2),matches_2dp=round(a,2)==v))
pd.DataFrame(cvcompare).to_csv(dest/'table7_comparison.csv',index=False,float_format='%.8f')
# Nominal arithmetic only on displayed fold values. Not confirmatory because of pipeline/fold dependence.
pairs=[]
for metric in metrics:
 for name in names[:-1]:
  pivot=fold.pivot(index='fold',columns='model',values=metric)
  diff=pivot[names[-1]]-pivot[name]; mean=diff.mean();sd=diff.std(ddof=1);se=sd/np.sqrt(len(diff));tt=mean/se;pp=2*t.sf(abs(tt),df=4);margin=t.ppf(.975,4)*se
  pairs.append(dict(metric=metric,comparison=f'Ensemble minus {name}',n=5,mean_difference=mean,sd_difference=sd,nominal_t=tt,nominal_p=pp,bonferroni_5_per_metric=min(1,pp*5),bonferroni_25_all=min(1,pp*25),nominal_ci95_lower=mean-margin,nominal_ci95_upper=mean+margin))
pd.DataFrame(pairs).to_csv(dest/'exploratory_paired_fold_checks.csv',index=False,float_format='%.8f')
checks=[]
for table,idx,m in [(5,4,5),(6,5,5),(10,9,6)]:
 for row in d.tables[idx].rows[1:]:
  label=row.cells[0].text.strip();tt=float(row.cells[1].text.split()[0]);pp=2*t.sf(abs(tt),4);checks.append(dict(table=table,comparison=label,reported_t=tt,assumed_df=4,conditional_p=pp,conditional_bonferroni=min(1,pp*m),family_size=m,conditional_significant=min(1,pp*m)<.05))
pd.DataFrame(checks).to_csv(dest/'conditional_historical_t_checks.csv',index=False,float_format='%.9f')
# Preserve printed evidence, not reconstructed historical files.
(dest/'notebook_cell15_saved_output.txt').write_text(s)
(dest/'notebook_cell0_saved_evaluations.txt').write_text(stream(0)[stream(0).index('📘 Random Forest Evaluation:'):])
(dest/'source_manifest.txt').write_text('\n'.join([f'{p.name}\nSHA256: {hashlib.sha256(p.read_bytes()).hexdigest()}\n' for p in [man,nb]])+'\nNotebook cell indices are zero-based. Figure 2 manually transcribed from the manuscript image. No code cells executed.\n')
print(hold.to_string(index=False));print(summ.to_string());print(pd.DataFrame(cvcompare).to_string(index=False));print(pd.DataFrame(pairs).query("metric in ['accuracy','roc_auc']").to_string(index=False));print(pd.DataFrame(checks).to_string(index=False))
