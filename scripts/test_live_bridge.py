import os,unittest,time
os.environ['CSI_DISABLE_WORKER']='1'
import live_bridge as bridge
from fastapi.testclient import TestClient
class BridgeTests(unittest.TestCase):
 def setUp(self):bridge.hub=bridge.Hub()
 def row(self,**changes):
  r=dict(timestamp='2026-10-13T00:00:00Z',prediction=1,p_empty=.06,p_occupied=.94,confidence=.94,stable_state='C\u00d3 NG\u01af\u1edcI',packet_count_384=30,packet_rate=10.,feature_status='OK',ood_status='IN_RANGE');r.update(changes);return r
 def online(self,**changes):
  bridge.hub.status({'kind':'packet','at':time.monotonic()});bridge.hub.window(self.row(**changes))
 def test_initial_no_csi(self):self.assertEqual(bridge.hub.snapshot()['state'],'OFFLINE')
 def test_prediction_ood_low_packet_and_errors(self):
  self.online();s=bridge.hub.snapshot();self.assertEqual(s['state'],'OCCUPIED');self.assertEqual(s['confidence'],.94)
  self.online(ood_status='OUT OF DISTRIBUTION');self.assertEqual(bridge.hub.snapshot()['state'],'OOD');self.assertIsNone(bridge.hub.snapshot()['stable_state'])
  self.online(packet_count_384=23,feature_status='INSUFFICIENT_PACKETS',prediction=None);s=bridge.hub.snapshot();self.assertEqual(s['state'],'CALIBRATING');self.assertIsNone(s['confidence'])
  for state in ['MODEL_ERROR','TRAFFIC_ERROR']:
   bridge.hub.status({'kind':'error','state':state,'detail':'test'});s=bridge.hub.snapshot();self.assertEqual(s['state'],state);self.assertIsNone(s['prediction'])
 def test_offline_at_six_seconds_clears_stale(self):
  self.online();now=bridge.hub.last_packet
  self.assertEqual(bridge.hub.snapshot(now+5.9)['state'],'OCCUPIED')
  s=bridge.hub.snapshot(now+6);self.assertEqual(s['state'],'OFFLINE');self.assertIsNone(s['confidence']);self.assertIsNone(s['stable_state'])
 def test_rest_and_websocket(self):
  with TestClient(bridge.app) as client:
   self.assertEqual(client.get('/api/status').json()['state'],'OFFLINE')
   with client.websocket_connect('/ws') as ws:self.assertEqual(ws.receive_json()['node_id'],1)
   self.assertEqual(client.post('/api/stop').status_code,403)
if __name__=='__main__':unittest.main()
