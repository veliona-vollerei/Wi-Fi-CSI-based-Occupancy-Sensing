"""Independent artifact audit after training; no model fitting."""
import json
from pathlib import Path
import unittest
import joblib
import numpy as np
import pandas as pd
import train_baseline_v1 as baseline
from functools import partial
pd.read_csv = partial(pd.read_csv, float_precision='round_trip')

class ArtifactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest=json.loads((baseline.MODELS/"manifest.json").read_text(encoding="utf-8"))
        cls.metrics=pd.read_csv(baseline.PROCESSED/"metrics.csv")
        cls.predictions=pd.read_csv(baseline.PROCESSED/"predictions_test.csv")

    def test_raw_integrity_and_counts(self):
        self.assertEqual(baseline.hashes(),self.manifest["raw_sha256"])
        self.assertEqual(len(self.metrics),90)
        self.assertEqual(len(self.predictions),7200)
        self.assertEqual(len(list(baseline.MODELS.glob("*.joblib"))),30)
        self.assertEqual(len(list((baseline.PROCESSED/"plots").glob("*.png"))),108)

    def test_splits_and_fusion_alignment(self):
        frames={name:pd.read_csv(baseline.PROCESSED/f"dataset_{name.lower()}.csv")
                for name in ("Node1","Node2","Fusion")}
        for name,f in frames.items():
            self.assertEqual(len(f),1200)
            self.assertFalse(f.duplicated(["label","window_id"]).any())
            for label in ("EMPTY","OCCUPIED"):
                part=f[f.label==label]
                np.testing.assert_array_equal(part.window_id,np.arange(600))
                for split,start,end in (("train",0,360),("validation",360,480),("test",480,600)):
                    block=part[part.split==split]
                    np.testing.assert_array_equal(block.window_id,np.arange(start,end))
                    np.testing.assert_array_equal(block.start_s,np.arange(start,end)*3)
                    self.assertTrue((block.end_s==block.start_s+3).all())
        for node in (1,2):
            for feature in baseline.BASE_FEATURES:
                np.testing.assert_array_equal(frames[f"Node{node}"][feature],
                                              frames["Fusion"][f"node{node}_{feature}"])
        np.testing.assert_array_equal(pd.read_csv(baseline.PROCESSED/"window_features.csv"),
                                      frames["Fusion"])

    def test_all_model_roundtrips_metrics_and_scalers(self):
        for path in sorted(baseline.MODELS.glob("*.joblib")):
            a=joblib.load(path)
            frame=pd.read_csv(baseline.PROCESSED/f"dataset_{a['dataset'].lower()}.csv")
            columns=a["feature_columns"]
            self.assertFalse(set(columns)&set(baseline.META))
            if a["model"]!="MajorityClass":
                self.assertEqual(columns,baseline.feature_columns(a["dataset"],a["feature_set"]))
            pipeline=a["pipeline"]
            train=frame[frame.split=="train"]
            if "scaler" in pipeline.named_steps:
                scaler=pipeline.named_steps["scaler"]
                self.assertEqual(scaler.n_samples_seen_,720)
                np.testing.assert_allclose(scaler.mean_,train[columns].mean(),rtol=1e-11,atol=1e-11)
                np.testing.assert_allclose(scaler.var_,train[columns].var(ddof=0),rtol=1e-11,atol=1e-11)
            if a["model"]=="HistGradientBoostingClassifier":
                self.assertFalse(pipeline.named_steps["model"].early_stopping)
            for split in ("train","validation","test"):
                part=frame[frame.split==split]
                pred=pipeline.predict(part[columns])
                prob=pipeline.predict_proba(part[columns])[:,1]
                expected=baseline.evaluate(part.target.to_numpy(),pred,prob)
                m=self.metrics[(self.metrics.dataset==a["dataset"]) &
                               (self.metrics.model==a["model"]) &
                               (self.metrics.feature_set==a["feature_set"]) &
                               (self.metrics.split==split)]
                self.assertEqual(len(m),1)
                for metric,value in expected.items():
                    if metric=="confusion_matrix":
                        self.assertEqual(json.loads(m.iloc[0][metric]),json.loads(value))
                    else:
                        self.assertAlmostEqual(float(m.iloc[0][metric]),value,places=10, msg=f"{path.name} {split} {metric}")
                if split=="test":
                    stored=self.predictions[(self.predictions.dataset==a["dataset"]) &
                                            (self.predictions.model==a["model"]) &
                                            (self.predictions.feature_set==a["feature_set"])]
                    self.assertEqual(len(stored),240)
                    np.testing.assert_array_equal(stored.y_pred,pred)
                    np.testing.assert_allclose(stored.p_occupied,prob,rtol=1e-12,atol=1e-12)
                    np.testing.assert_array_equal(stored.window_id,part.window_id)

    def test_majority_and_disclaimer(self):
        test=self.metrics[(self.metrics.model=="MajorityClass")&(self.metrics.split=="test")]
        self.assertEqual(len(test),3)
        self.assertTrue((test.accuracy==.5).all())
        self.assertTrue((test.roc_auc==.5).all())
        self.assertTrue((test.recall==0).all())
        self.assertIn(baseline.NOTICE,(baseline.PROCESSED/"report.md").read_text(encoding="utf-8"))

if __name__=="__main__":
    unittest.main(verbosity=2)


