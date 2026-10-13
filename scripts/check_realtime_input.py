"""Reuse original presence ICMP scheduler; inspect UDP, never infer or write raw."""
import collections,csv,hashlib,json,socket,sys,threading,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OLD=Path('C:/Users/dinht/ruview-traffic')
sys.path.insert(0,str(OLD))
from windows_traffic import WindowsIcmp,run_schedule
from traffic_common import JsonLog,now_ns
from udp_receiver_test import inspect

def quantile(values,q):
 a=sorted(values);i=(len(a)-1)*q;lo=int(i);hi=min(lo+1,len(a)-1)
 return a[lo]+(a[hi]-a[lo])*(i-lo)
def stats(a):
 return dict(n=len(a),min=min(a),p05=quantile(a,.05),p25=quantile(a,.25),median=quantile(a,.5),p75=quantile(a,.75),p95=quantile(a,.95),max=max(a),mean=sum(a)/len(a))

def main():
 out=ROOT/'analysis'/('traffic_input_'+time.strftime('%Y%m%d_%H%M%S'));out.mkdir()
 print('OUTPUT',out,flush=True)
 log=JsonLog(out/'generator.jsonl');stop=threading.Event();results=[];failures=[]
 hashes={p:hashlib.sha256((OLD/p).read_bytes()).hexdigest() for p in ['windows_traffic.py','traffic_common.py','presence_windows.py']}
 sock=socket.socket(socket.AF_INET,socket.SOCK_DGRAM);sock.setsockopt(socket.SOL_SOCKET,socket.SO_RCVBUF,4*1024*1024);sock.bind(('0.0.0.0',5005))
 start=now_ns()+1_000_000_000;measure=start+120_000_000_000;end=measure+60_000_000_000
 phase=dict(name='CONSTANT_10HZ',rate=10,start_ns=start,end_ns=end)
 def generate():
  try:results.extend(run_schedule(WindowsIcmp(),[phase],('192.168.1.137',),log,stop))
  except BaseException as e:failures.append(str(e));stop.set()
 thread=threading.Thread(target=generate);thread.start()
 counts=collections.Counter();lengths=collections.Counter();sources=collections.Counter();nodes=collections.Counter();malformed=collections.Counter();other=collections.Counter();windows=[0]*20;seconds=[0]*60;next_progress=start
 try:
  while now_ns()<end and not stop.is_set():
   now=now_ns()
   if now>=next_progress:
    print('elapsed_s',round((now-start)/1e9),'measuring',now>=measure,'counts',dict(counts),flush=True);next_progress+=30_000_000_000
   sock.settimeout(max(.001,min(.2,(end-now)/1e9)))
   try:data,addr=sock.recvfrom(65535)
   except socket.timeout:continue
   stamp=now_ns()
   if not measure<=stamp<end:continue
   counts['udp']+=1;sources[addr[0]]+=1
   try:item=inspect(data)
   except ValueError as e:malformed[str(e)]+=1;continue
   if item['kind']!='csi':other[item['magic']]+=1;continue
   counts['csi']+=1;lengths[str(item['length'])]+=1;nodes[str(item['node'])]+=1
   if addr[0]=='192.168.1.137' and item['node']==1 and item['length']==384:
    counts['node1_384']+=1;windows[(stamp-measure)//3_000_000_000]+=1;seconds[(stamp-measure)//1_000_000_000]+=1
 finally:
  stop.set();thread.join(timeout=5);sock.close();log.close()
 if thread.is_alive():raise RuntimeError('Generator did not stop')
 rows=[r for r in results if measure<=r['api_call_monotonic_ns']<end]
 events=[json.loads(line) for line in (out/'generator.jsonl').read_text().splitlines()]
 skips=collections.Counter(e['reason'] for e in events if e['event']=='skipped' and measure<=e['scheduled_monotonic_ns']<end)
 training=list(csv.DictReader((ROOT/'processed/baseline_v1/dataset_node1.csv').open()))
 reference={}
 for label in ['EMPTY','OCCUPIED']:
  for split in ['train','all']:
   vals=[int(r['packet_count']) for r in training if r['label']==label and (split=='all' or r['split']==split)]
   reference[label+'_'+split]=dict(stats(vals),csi_384_per_s=sum(vals)/(3*len(vals)))
 report=dict(measurement_seconds=60,pre_roll_seconds=120,measurement_start_ns=measure,measurement_end_ns=end,clock='perf_counter_ns',generator_source=str(OLD),source_sha256=hashes,
 generator=dict(protocol='ICMP Echo / Windows IcmpSendEcho',target='192.168.1.137',requested_rate=10,scheduled_requests=600,actual_calls=len(rows),actual_rate=len(rows)/60,replies=sum(r['reply_ok'] for r in rows),timeout=sum(r['timed_out'] for r in rows),errors=sum(not r['reply_ok'] and not r['timed_out'] for r in rows),skipped=sum(skips.values()),skipped_reasons=dict(skips),pacing_error_ms=stats([r['pacing_error_ms'] for r in rows]) if rows else None,failures=failures),
 udp=dict(counts=dict(counts),udp_per_s=counts['udp']/60,csi_per_s=counts['csi']/60,csi_384_per_s=lengths['384']/60,csi_128_per_s=lengths['128']/60,csi_256_per_s=lengths['256']/60,source_ips=dict(sources),node_ids=dict(nodes),payload_lengths=dict(lengths),malformed=sum(malformed.values()),malformed_reasons=dict(malformed),non_csi_magic_counts=dict(other),node1_384_windows_3s=windows,node1_384_window_stats=stats(windows),node1_384_seconds=seconds),training_reference=reference)
 (out/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report,indent=2),flush=True)
if __name__=='__main__':main()
