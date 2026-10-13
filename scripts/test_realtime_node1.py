import unittest,json,base64
from pathlib import Path
import numpy as np
import pandas as pd
from realtime_node1 import ROOT,load_assets,extract,Engine,predict,FEATURES,MODELS

class RealtimeTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):cls.models,cls.train=load_assets()
 def test_replay_matches_training_csv(self):
  table=pd.read_csv(ROOT/'processed/baseline_v1/dataset_node1.csv')
  for label in ['EMPTY','OCCUPIED']:
   folder=ROOT/'raw'/('presence_'+label.lower()+'_002')
   meta=json.loads((folder/'metadata.json').read_text(encoding='utf-8-sig'))
   start=meta['presence_pilot']['interval']['start_pi_ns']
   run=meta['runs'][0]['receiver_run_id'];buckets=[[],[],[]]
   with (folder/'node_01.jsonl').open() as f:
    for line in f:
     r=json.loads(line)
     if r.get('receiver_run_id')!=run:continue
     t=r['host_rx_monotonic_ns']
     if t>=start+9_000_000_000:break
     if t<start or r.get('packet_type')!='csi':continue
     data=base64.b64decode(r['datagram_b64'])
     if len(data)!=404:continue
     rssi=int.from_bytes(data[16:17],signed=True)
     buckets[(t-start)//3_000_000_000].append((t,data,rssi))
   for wid,packets in enumerate(buckets):
    actual=extract(packets);expected=table[(table.label==label)&(table.window_id==wid)].iloc[0]
    for feature in FEATURES+['packet_count','mean_rssi','std_rssi','median_iat_ms']:
     np.testing.assert_allclose(actual[feature],expected[feature],rtol=1e-12,atol=1e-12)
 def test_all_saved_models_probability(self):
  row=self.train.iloc[0].to_dict()
  for a in self.models.values():
   result=predict(a,row)
   self.assertAlmostEqual(result['p_empty']+result['p_occupied'],1)
   self.assertEqual(result['confidence'],max(result['p_empty'],result['p_occupied']))
 def test_sparse_window_no_prediction(self):
  e=Engine(self.models,self.train)
  r=e.window([])
  self.assertIsNone(r['prediction']);self.assertEqual(r['feature_status'],'INSUFFICIENT_PACKETS')
 def test_wrong_payload_rejected(self):
  data=bytes.fromhex('010011c5')+bytes(16)+bytes(128)
  with self.assertRaises(ValueError):extract([(0,data,-30)])
 def test_calibration_gate_ood_and_smoothing(self):
  from unittest.mock import patch
  e=Engine(self.models,self.train)
  values=self.train.iloc[0].to_dict();values['packet_count']=30
  with patch('realtime_node1.extract',return_value=values):
   for _ in range(20):
    row=e.window([]);self.assertIsNone(row['prediction'])
   self.assertIsNotNone(e.check)
   for i in range(3):
    row=e.window([])
    self.assertEqual(row['ood_status'],'IN_RANGE')
    self.assertEqual(row['confidence'],max(row['p_empty'],row['p_occupied']))
    if i<2:self.assertIsNone(row['stable_state'])
   self.assertIsNotNone(row['stable_state'])
  shifted=dict(values,csi_mean_amplitude=float(self.train.csi_mean_amplitude.max())*100)
  with patch('realtime_node1.extract',return_value=shifted):
   row=e.window([])
   self.assertEqual(row['ood_status'],'OUT OF DISTRIBUTION')
   self.assertIsNone(row['stable_state']);self.assertEqual(len(e.history),0)
 def test_distribution_shift_inside_global_range_is_ood(self):
  from realtime_node1 import distribution
  train=pd.DataFrame([{**{f:x for f in FEATURES},'label':label} for label in ['EMPTY','OCCUPIED'] for x in [0,9,10,11,12,100]])
  live=[{f:1.0 for f in FEATURES} for _ in range(20)]
  result=distribution(live,train)
  for row in result:
   self.assertEqual(row['outside_train_range_fraction'],0)
   self.assertTrue(row['outside_both_class_fences'])
   self.assertTrue(row['severe'])
if __name__=='__main__':unittest.main()
