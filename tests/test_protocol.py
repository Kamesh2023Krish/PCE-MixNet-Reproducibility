"""Data-free software checks; these do not train or evaluate a diabetes model."""
import unittest
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from pce_mixnet import (Preprocessor, original_split, mixup, FittedEnsemble, score,
                        paired_statistics, BASE, ENSEMBLE, FEATURES)
CFG = json.loads((Path(__file__).resolve().parents[1]/"config.json").read_text())

class Tests(unittest.TestCase):
    def test_split(self):
        y=np.array([0]*500+[1]*268)
        a,b,c=original_split(y,CFG)
        self.assertEqual((len(a),len(b),len(c)),(491,123,154))
        self.assertEqual(len(set(a)|set(b)|set(c)),768)
        self.assertFalse(set(a)&set(b) or set(a)&set(c) or set(b)&set(c))
        self.assertTrue(all(np.array_equal(i,j) for i,j in zip((a,b,c),original_split(y,CFG))))
    def test_preprocessor(self):
        x=np.arange(1,81,dtype=float).reshape(10,8)
        x[0,1]=0; x[0,0]=0
        prep=Preprocessor(CFG); z=prep.fit_transform(x)
        self.assertEqual(z.shape,(10,44))
        self.assertEqual(prep.clinical_imputed(x)[0,0],0)
        self.assertEqual(prep.imputer.statistics_[1],np.median(x[1:,1]))
        med=prep.imputer.statistics_.copy(); mean=prep.scaler.mean_.copy()
        prep.transform(np.ones((3,8))*1e6)
        np.testing.assert_array_equal(med,prep.imputer.statistics_)
        np.testing.assert_array_equal(mean,prep.scaler.mean_)
        self.assertEqual(len(prep.poly.get_feature_names_out(FEATURES)),44)
    def test_mixup(self):
        x=np.array([[0.,1.],[1.,0.],[2.,2.]],dtype=np.float32); y=np.array([0,1,0])
        a,b,line=mixup(x,y,11,.2,np.random.default_rng(42))
        self.assertEqual(a.shape,(11,2)); self.assertEqual(len(line),8)
        np.testing.assert_array_equal(a[:3],x)
        np.testing.assert_array_equal(b[3:],(line.soft_target>=.5).astype(int))
        for row in line.to_dict("records"):
            np.testing.assert_allclose(a[row["augmented_index"]],
                row["lambda"] * x[row["parent_a_adasyn_pool_index"]] + (1-row["lambda"])*x[row["parent_b_adasyn_pool_index"]],
                atol=1e-6)
    def test_equal_vote_and_metrics(self):
        class Rep:
            def transform(self,x): return x
            def for_model(self,n,z): return z
        class M:
            classes_=[0,1]
            def __init__(self,p): self.p=p
            def predict_proba(self,x): return np.tile([1-self.p,self.p],(len(x),1))
        e=FittedEnsemble(); e.rep=Rep()
        e.models={n:M(p) for n,p in zip(BASE,[.1,.2,.3,.4,.5])}
        np.testing.assert_allclose(e.predict_proba(np.zeros((2,8)))[:,1],[.3,.3])
        s=score(np.array([0,1]),np.array([.2,.8])); self.assertEqual(s["accuracy"],1.)
        self.assertEqual(s["tp"],1); self.assertEqual(s["tn"],1)
    def test_statistics(self):
        rows=[]
        for f in range(1,6):
            for n in BASE+[ENSEMBLE]:
                rows.append({"model":n,"fold":f,**{k:.5+(.01*f if n==ENSEMBLE else 0.)
                       for k in ["accuracy","precision","recall","f1","roc_auc","average_precision"]}})
        result=paired_statistics(pd.DataFrame(rows))
        self.assertEqual(len(result),30)
        self.assertTrue((result.df==4).all())
        np.testing.assert_allclose(result.bonferroni_p,np.minimum(1,result.raw_p*5))
if __name__=="__main__": unittest.main()
