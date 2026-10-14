"""Offline candidate comparison; baseline v1 artifacts and sources remain unchanged."""
import argparse,base64,collections,hashlib,json
from pathlib import Path
import numpy as np
import csi_viewer as viewer
from csi_filter_candidate import filter_amplitude,VERSION
ROOT=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser();p.add_argument("session",type=Path);args=p.parse_args()
    session=args.session.resolve();meta=json.loads((session/"metadata.json").read_text())
    if not meta["completed"]:raise ValueError("Incomplete session; inspect raw, do not silently train")
    out=ROOT/"processed"/"additional_sessions"/session.name
    out.mkdir(parents=True,exist_ok=False)
    left=meta["interval"]["start_ns"];right=meta["interval"]["end_ns"]
    width=3_000_000_000;group=[];wid=0;counts=collections.Counter()
    def emit(f,w,packets):
        valid=len(packets)>=24
        report=dict(session_id=session.name,label=meta["label"],target=meta["target"],
            window_id=w,start_s=w*3,end_s=(w+1)*3,packet_count=len(packets),
            quality="OK" if valid else "INSUFFICIENT_PACKETS",candidate_version=VERSION,
            baseline_v1_compatible=False)
        if packets:
            matrix=np.stack([viewer.amplitude(r["datagram_b64"],384) for r in packets])
            times=np.array([r["host_rx_monotonic_ns"] for r in packets],dtype=np.int64)
            rssi=np.array([r["rssi_dbm"] for r in packets],dtype=float)
            filtered,changed=filter_amplitude(matrix)
            report["replaced_fraction"]=changed/matrix.size
            if valid:
                report["unfiltered"]=viewer.window_features(matrix,times,rssi)[0]
                report["filtered_candidate"]=viewer.window_features(filtered,times,rssi)[0]
        f.write(json.dumps(report,allow_nan=False)+"\n")
    with (out/"window_comparison.jsonl").open("x",encoding="utf-8") as dest:
        with (session/"packets.jsonl").open(encoding="utf-8") as source:
            for line in source:
                r=json.loads(line);t=r["host_rx_monotonic_ns"]
                if not left<=t<right:continue
                w=(t-left)//width
                while wid<w:emit(dest,wid,group);group=[];wid+=1
                if r.get("packet_type")=="csi" and r.get("node_id")==1 and r["udp_src_ip"]==meta["source_ip"] and r.get("csi_len_bytes")==384:
                    group.append(r)
            while wid<(right-left)//width:emit(dest,wid,group);group=[];wid+=1
    (out/"manifest.json").write_text(json.dumps(dict(source_session=str(session),filter=VERSION,
        filter_sha256=hashlib.sha256((ROOT/"scripts/csi_filter_candidate.py").read_bytes()).hexdigest(),
        feature_source_sha256=hashlib.sha256((ROOT/"scripts/csi_viewer.py").read_bytes()).hexdigest(),
        production_enabled=False,requires_new_training_and_independent_session_validation=True),indent=2))
    print(out)
if __name__=="__main__":main()
