"""Reconstruct candidate split and compare saved summaries; NO fitting/prediction.
Usage: python audit_recovered_csvs.py DATASET METRICS OUTPUT_DIR
Requires pandas, numpy, scikit-learn. Match notebook cell 0 split only.
"""
import argparse, csv, hashlib, json, collections
from pathlib import Path
import pandas as pd
import numpy as np
import sklearn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument("dataset",type=Path);p.add_argument("metrics",type=Path);p.add_argument("out",type=Path);a=p.parse_args()
 a.out.mkdir(exist_ok=True,parents=True)
 d=pd.read_csv(a.dataset); m=pd.read_csv(a.metrics)
 with a.dataset.open(newline='',encoding='utf-8-sig') as f:
  reader=csv.reader(f);header=next(reader); raw=list(map(tuple,reader))
 assert len(raw)==len(d) and header==list(d.columns)
 y=LabelEncoder().fit_transform(d.Outcome)
 assert list(sorted(set(y)))==[0,1]
 trval,te,ytrval,yte=train_test_split(np.arange(len(d)),y,stratify=y,test_size=.2,random_state=42)
 tr,va,ytr,yva=train_test_split(trval,ytrval,stratify=ytrval,test_size=.2,random_state=42)
 parts={'train':tr,'validation':va,'test':te}
 groups={};group_ids=[groups.setdefault(r,len(groups)) for r in raw]
 g=np.array(group_ids); partsets={name:set(g[ids]) for name,ids in parts.items()}
 counts=collections.Counter(map(tuple,raw))
 summary=[];overlap=[];idx=[]
 for name,ids in parts.items():
  summary.append(dict(partition=name,n=len(ids),negative=int((y[ids]==0).sum()),positive=int((y[ids]==1).sum()),unique_rows=len(partsets[name])))
  for idxpos,i in enumerate(ids):idx.append(dict(row_index_zero_based=int(i),partition=name,position_in_partition=idxpos,exact_row_group_id=int(g[i])))
  for other,other_set in partsets.items():
   if other==name:continue
   n=int(np.isin(g[ids],list(other_set)).sum())
   overlap.append(dict(source_partition=name,comparison_partition=other,source_rows=len(ids),matching_rows=n,matching_fraction=n/len(ids),matching_unique_groups=len(partsets[name]&other_set)))
 n=int(np.isin(g[te],list(partsets['train']|partsets['validation'])).sum())
 overlap.append(dict(source_partition='test',comparison_partition='train_or_validation',source_rows=len(te),matching_rows=n,matching_fraction=n/len(te),matching_unique_groups=len(partsets['test']&(partsets['train']|partsets['validation']))))
 pd.DataFrame(summary).to_csv(a.out/'reconstructed_partition_summary.csv',index=False)
 pd.DataFrame(overlap).to_csv(a.out/'reconstructed_partition_overlap.csv',index=False)
 pd.DataFrame(idx).sort_values('row_index_zero_based').to_csv(a.out/'reconstructed_split_row_indices.csv',index=False)
 # Aggregate integer count consistency conditional on 500 reconstructed test cases.
 combos=[]
 for r in m.itertuples(index=False,name=None):
  model,acc,pr,rec,f1,auc=r
  tp=round(float(rec)*sum(yte));fn=int(sum(yte)-tp);tn=round(float(acc)*len(yte))-tp;fp=len(yte)-int(sum(yte))-tn
  recomputed=[(tp+tn)/len(yte),tp/(tp+fp),tp/(tp+fn),2*tp/(2*tp+fn+fp)]
  e=max(abs(np.array(recomputed)-[acc,pr,rec,f1]))
  combos.append(dict(model=model,TN=tn,FP=fp,FN=fn,TP=tp,assumed_n=len(yte),assumed_negative=int((yte==0).sum()),assumed_positive=int(sum(yte)),max_absolute_metric_error=e,accuracy=acc,precision=pr,recall=rec,f1=f1,reported_csv_auc=auc,auc_independently_verified=False))
 pd.DataFrame(combos).to_csv(a.out/'conditional_confusion_counts_from_saved_metrics.csv',index=False)
 pd.DataFrame([{'multiplicity':k,'distinct_exact_rows':v,'total_rows':k*v} for k,v in sorted(collections.Counter(counts.values()).items())]).to_csv(a.out/'exact_row_multiplicity.csv',index=False)
 data=dict(dataset=a.dataset.name,dataset_sha256=sha(a.dataset),metrics=a.metrics.name,metrics_sha256=sha(a.metrics),pandas=pd.__version__,sklearn=sklearn.__version__,numpy=np.__version__,total_rows=len(d),input_features=len(d.columns)-1,unique_raw_csv_records=len(counts),duplicate_rows_beyond_first=len(d)-len(counts),parsed_numeric_unique_rows=len(d.drop_duplicates()),missing_values=int(d.isna().sum().sum()),classes={str(k):int(v) for k,v in d.Outcome.value_counts().items()},exact_multiplicity={str(k):v for k,v in collections.Counter(counts.values()).items()},candidate_split_only=True,no_training=True)
 (a.out/'audit_metadata.json').write_text(json.dumps(data,indent=2))
 print(json.dumps(data,indent=2));print(pd.DataFrame(overlap).to_string(index=False))
if __name__=='__main__':main()
