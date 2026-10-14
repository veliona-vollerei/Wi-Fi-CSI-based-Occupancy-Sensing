import base64,json,pathlib,sys,unittest
import numpy as np
from csi_filter_candidate import filter_amplitude
from collect_presence_session import record
import csi_viewer as viewer
class CollectionTests(unittest.TestCase):
 def test_exact_raw_roundtrip_and_header(self):
  p=pathlib.Path(__file__).resolve().parents[1]/"raw/presence_empty_002/node_01.jsonl"
  with p.open() as f:
   r=next(json.loads(s) for s in f if json.loads(s).get("csi_len_bytes")==384)
  data=base64.b64decode(r["datagram_b64"])
  row=record(data,("192.168.1.137",5005),123,456,"smoke")
  self.assertEqual(base64.b64decode(row["datagram_b64"]),data)
  self.assertEqual(row["csi_len_bytes"],384)
  self.assertEqual(row["rssi_dbm"],r["rssi_dbm"])
  self.assertEqual(row["noise_floor_dbm"],r["noise_floor_dbm"])
  self.assertEqual(viewer.amplitude(row["datagram_b64"],384).shape,(192,))
 def test_filter_constant_and_isolated_spike(self):
  x=np.full((30,192),10.)
  y,c=filter_amplitude(x);np.testing.assert_array_equal(x,y);self.assertEqual(c,0)
  x[10,3]=100.;saved=x.copy();y,c=filter_amplitude(x)
  self.assertEqual(y[10,3],10.);self.assertEqual(c,1)
  np.testing.assert_array_equal(x,saved)
 def test_filter_has_no_future_dependency(self):
  rng=np.random.default_rng(3);x=rng.normal(10,2,(40,192))
  full,_=filter_amplitude(x);prefix,_=filter_amplitude(x[:20])
  np.testing.assert_array_equal(full[:20],prefix)
 def test_filter_does_not_flatten_sustained_level_forever(self):
  x=np.full((30,192),10.);x[10:]=30.
  y,_=filter_amplitude(x);np.testing.assert_array_equal(y[15:],x[15:])
 def test_malformed_stays_recorded(self):
  row=record(bytes.fromhex("010011c5"),("x",1),1,2,"test")
  self.assertEqual(row["packet_type"],"malformed");self.assertTrue(row["validation_errors"])
if __name__=="__main__":unittest.main()
