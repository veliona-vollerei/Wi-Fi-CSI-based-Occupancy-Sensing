"""Node 1 CLI: original traffic + original feature code + saved pipelines only."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import argparse, base64, collections, csv, hashlib, json, logging, queue, socket, sys, threading, time
from datetime import datetime, timezone
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
logging.getLogger("streamlit").setLevel(logging.ERROR)
import csi_viewer as viewer
from udp_receiver_test import inspect

ROOT=Path(__file__).resolve().parents[1]
OLD=Path("C:/Users/dinht/ruview-traffic")
sys.path.insert(0,str(OLD))
from windows_traffic import WindowsIcmp, run_schedule
from traffic_common import JsonLog, now_ns
WIDTH=3_000_000_000
MODELS=["HistGradientBoostingClassifier","RandomForestClassifier","LogisticRegression"]
OOD_POLICY="train_range_plus_both_class_tukey_1.5iqr_v1"
LABELS={0:"KHÔNG CÓ NGƯỜI",1:"CÓ NGƯỜI"}
FEATURES=["temporal_motion_energy","mean_temporal_std","temporal_rms_difference","csi_mean_amplitude"]

def load_assets():
    manifest=json.loads((ROOT/"models/baseline_v1/manifest.json").read_text())
    actual=hashlib.sha256((ROOT/"scripts/csi_viewer.py").read_bytes()).hexdigest()
    if actual != manifest["source_sha256"]["csi_viewer.py"]:
        raise RuntimeError("Training feature source hash changed; stop")
    import sklearn
    if sklearn.__version__ != manifest["versions"]["sklearn"]:
        raise RuntimeError("sklearn must match training version")
    artifacts={}
    for name in MODELS:
        filename=f"Node1__A_CSI_only__{name}.joblib"
        entry=next(a for a in manifest["fit_audit"] if a["artifact"]==filename)
        a=joblib.load(ROOT/"models/baseline_v1"/filename)
        if a["dataset"]!="Node1" or a["feature_columns"]!=FEATURES or entry["feature_columns"]!=FEATURES or a["window_seconds"]!=3 or a["payload_bytes"]!=384:
            raise RuntimeError("Artifact contract mismatch")
        if set(a["pipeline"].classes_)!={0,1}: raise RuntimeError("Unexpected classes")
        artifacts[name]=a
    train=pd.read_csv(ROOT/"processed/baseline_v1/dataset_node1.csv")
    return artifacts,train[train.split=="train"].copy()

def extract(packets):
    # Exactly the training decoder and window statistic function; no new formulas.
    matrices=[viewer.amplitude(base64.b64encode(data).decode("ascii"),384) for _,data,_ in packets]
    matrix=np.stack(matrices) if matrices else np.empty((0,192))
    return viewer.window_features(matrix,np.asarray([p[0] for p in packets],dtype=np.int64),
                                  np.asarray([p[2] for p in packets],dtype=np.float64))[0]

def distribution(live,train):
    rows=[]
    for f in FEATURES:
        values=pd.Series([x[f] for x in live])
        lo,hi=float(train[f].min()),float(train[f].max())
        row=dict(feature=f,live_median=float(values.median()),live_p25=float(values.quantile(.25)),
                 live_p75=float(values.quantile(.75)),train_min=lo,train_max=hi,
                 outside_train_range_fraction=float(((values<lo)|(values>hi)).mean()))
        for label in ("EMPTY","OCCUPIED"):
            v=train.loc[train.label==label,f]
            for key,q in (("median",.5),("p25",.25),("p75",.75)):
                row[label+"_"+key]=float(v.quantile(q))
        outside_fences=[]
        for label in ("EMPTY","OCCUPIED"):
            q1,q3=row[label+"_p25"],row[label+"_p75"]
            spread=q3-q1
            lower,upper=q1-1.5*spread,q3+1.5*spread
            row[label+"_fence_low"],row[label+"_fence_high"]=lower,upper
            outside_fences.append(row["live_median"]<lower or row["live_median"]>upper)
        row["outside_both_class_fences"]=all(outside_fences)
        row["severe"]=bool(row["live_median"]<lo or row["live_median"]>hi or row["outside_train_range_fraction"]>.5 or all(outside_fences))
        rows.append(row)
    return rows

def predict(artifact,features):
    frame=pd.DataFrame([{f:features[f] for f in artifact["feature_columns"]}])
    model=artifact["pipeline"]
    prediction=int(model.predict(frame)[0])
    probs=model.predict_proba(frame)[0]
    by_class={int(c):float(p) for c,p in zip(model.classes_,probs)}
    return dict(prediction=prediction,p_empty=by_class[0],p_occupied=by_class[1],confidence=float(max(probs)))

class Engine:
    def __init__(self,artifacts,train):
        self.artifacts=artifacts;self.train=train;self.calibration=[];self.check=None
        self.history=collections.deque(maxlen=3)
    def window(self,packets,overflow=False):
        f=extract(packets)
        row=dict(f,packet_count_384=f["packet_count"],packet_rate=f["packet_count"]/3,
                 prediction=None,p_empty=None,p_occupied=None,confidence=None,stable_state=None,
                 feature_status="OK",ood_status="NOT_CHECKED",display_state="ĐANG THU TÍN HIỆU",model_outputs={})
        if overflow or f["packet_count"]<24 or not all(np.isfinite(f[x]) for x in FEATURES):
            row["feature_status"]="OVERFLOW" if overflow else "INSUFFICIENT_PACKETS"
            self.history.clear()
            return row
        if self.check is None:
            self.calibration.append(f)
            row["feature_status"]="CALIBRATING"
            row["ood_status"]="CALIBRATING"
            if len(self.calibration)>=20:
                self.check=distribution(self.calibration,self.train)
            self.history.clear()
            return row
        outside=[f[x]<self.train[x].min() or f[x]>self.train[x].max() for x in FEATURES]
        severe=any(x["severe"] for x in self.check) or sum(outside)>=2
        row["ood_status"]="OUT OF DISTRIBUTION" if severe or any(outside) else "IN_RANGE"
        # Diagnostic probabilities remain genuine, even when OOD. Never present OOD as reliable.
        outputs={name:predict(a,f) for name,a in self.artifacts.items()}
        row["model_outputs"]=outputs
        row.update(outputs[MODELS[0]])
        if row["ood_status"]!="IN_RANGE":
            self.history.clear();row["display_state"]="OUT OF DISTRIBUTION"
        else:
            self.history.append(row["prediction"])
            row["display_state"]=LABELS[row["prediction"]]
            if len(self.history)==3:
                row["stable_state"]=LABELS[collections.Counter(self.history).most_common(1)[0][0]]
        return row

def main(argv=None, on_window=None, on_status=None, stop_event=None):
    if hasattr(sys.stdout,"reconfigure"):sys.stdout.reconfigure(encoding="utf-8")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--windows",type=int,default=60,help="3s windows, including initial 20 calibration windows")
    p.add_argument("--pre-roll",type=int,default=120)
    p.add_argument("--operator-label",choices=["EMPTY","OCCUPIED"],default=None,
                   help="Use ONLY after operator confirms room condition for the entire run")
    p.add_argument("--calibration-run",type=Path,help="Reuse fixed 20-window OOD check from completed unlabeled run")
    args=p.parse_args(argv)
    if args.windows<21 or args.pre_roll<0: p.error("Need >=21 windows and nonnegative pre-roll")
    artifacts,train=load_assets();engine=Engine(artifacts,train)
    calibration_source=None
    if args.calibration_run:
        reference=json.loads((args.calibration_run/"summary.json").read_text(encoding="utf-8"))
        if reference.get("ood_policy")!=OOD_POLICY:raise RuntimeError("Calibration OOD policy differs")
        expected=hashlib.sha256((ROOT/"scripts/csi_viewer.py").read_bytes()).hexdigest()
        if reference["feature_source_sha256"]!=expected or reference["feature_columns"]!=FEATURES:
            raise RuntimeError("Calibration feature contract changed")
        for name in MODELS:
            digest=hashlib.sha256((ROOT/"models/baseline_v1"/f"Node1__A_CSI_only__{name}.joblib").read_bytes()).hexdigest()
            if reference["artifact_sha256"][name]!=digest:raise RuntimeError("Calibration model changed")
        check=pd.read_csv(args.calibration_run/"feature_distribution_20.csv")
        if list(check.feature)!=FEATURES or reference["calibration_windows"]!=20:
            raise RuntimeError("Need completed 20-window calibration")
        engine.check=check.to_dict("records")
        calibration_source=str(args.calibration_run.resolve())
    out=ROOT/"analysis/realtime_inference";out.mkdir(parents=True,exist_ok=True)
    run_id=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    run=out/run_id;run.mkdir()
    log=JsonLog(run/"generator.jsonl");stop=stop_event if stop_event is not None else threading.Event();events=queue.Queue(maxsize=10000)
    counters=collections.Counter();errors=[];traffic=[]
    sock=socket.socket(socket.AF_INET,socket.SOCK_DGRAM);sock.setsockopt(socket.SOL_SOCKET,socket.SO_RCVBUF,4*1024*1024)
    sock.bind(("0.0.0.0",5005));sock.settimeout(.2)
    start=now_ns()+1_000_000_000
    origin=start+args.pre_roll*1_000_000_000;end=origin+args.windows*WIDTH
    utc_origin=time.time()+(origin-now_ns())/1e9
    def receive():
        try:
            while not stop.is_set():
                try:data,source=sock.recvfrom(65535)
                except socket.timeout:continue
                stamp=now_ns();counters["udp"]+=1
                if source[0]!="192.168.1.137":counters["foreign_source"]+=1;continue
                try:item=inspect(data)
                except ValueError:counters["malformed"]+=1;continue
                if item["kind"]!="csi":counters["non_csi"]+=1;continue
                if item["node"]!=1:counters["other_node"]+=1;continue
                counters["csi_"+str(item["length"])]+=1
                if item["length"]!=384:continue
                if on_status:on_status({"kind":"packet","at":time.monotonic()})
                if stamp<origin or stamp>=end:continue
                try:events.put_nowait((stamp,data,item["rssi"]))
                except queue.Full:counters["queue_overflow"]+=1;stop.set()
        except Exception as e:errors.append(str(e));stop.set()
    def generate():
        try:traffic.extend(run_schedule(WindowsIcmp(),[dict(name="CONSTANT_10HZ",rate=10,start_ns=start,end_ns=end)],("192.168.1.137",),log,stop))
        except Exception as e:
            errors.append(str(e));stop.set()
            if on_status:on_status({"kind":"error","state":"TRAFFIC_ERROR","detail":str(e)})
    fields=["run_id","timestamp","window_start","window_end","window_id","operator_label",
            "packet_count_384","packet_rate","prediction","p_empty","p_occupied","confidence",
            "stable_state","ood_status","feature_status","display_state"]+viewer.FEATURES+["model_outputs"]
    fields=list(dict.fromkeys(fields))
    csvpath=out/"predictions_live.csv"
    if csvpath.exists():
        with csvpath.open(encoding="utf-8",newline="") as h:
            if next(csv.reader(h),[])!=fields:raise RuntimeError("Existing CSV schema differs; refusing overwrite")
    threads=[threading.Thread(target=receive),threading.Thread(target=generate)]
    for thread in threads:thread.start()
    rows=[];pending=None;check_written=False
    print("RUN",run_id,"pre-roll",args.pre_roll,"seconds; HGB primary; operator label",args.operator_label,flush=True)
    try:
        with csvpath.open("a",encoding="utf-8",newline="") as h:
            writer=csv.DictWriter(h,fieldnames=fields)
            if h.tell()==0:writer.writeheader();h.flush()
            for wid in range(args.windows):
                left=origin+wid*WIDTH;right=left+WIDTH;packets=[];overflow=False
                while not stop.is_set():
                    if pending is None:
                        timeout=max(.001,min(.2,(right-now_ns())/1e9))
                        try:pending=events.get(timeout=timeout)
                        except queue.Empty:
                            if now_ns()>=right:break
                            continue
                    if pending[0]>=right:break
                    if pending[0]>=left:
                        if len(packets)<512:packets.append(pending)
                        else:overflow=True
                    pending=None
                if stop.is_set():break
                row=engine.window(packets,overflow)
                row.update(run_id=run_id,window_id=wid,operator_label=args.operator_label,
                           timestamp=datetime.now(timezone.utc).isoformat(),
                           window_start=datetime.fromtimestamp(utc_origin+3*wid,timezone.utc).isoformat(),
                           window_end=datetime.fromtimestamp(utc_origin+3*(wid+1),timezone.utc).isoformat())
                if on_window:on_window(row)
                rows.append(row)
                saved={k:row.get(k) for k in fields};saved["model_outputs"]=json.dumps(row["model_outputs"])
                writer.writerow(saved);h.flush()
                print(json.dumps({k:row[k] for k in ["window_id","packet_count_384","feature_status","prediction","confidence","stable_state","ood_status","display_state"]},ensure_ascii=False),flush=True)
                if len(rows)>1200:rows.pop(0)
                if engine.check is not None and not check_written and calibration_source is None:
                    pd.DataFrame(engine.check).to_csv(run/"feature_distribution_20.csv",index=False)
                    check_written=True
                    print("20_WINDOW_CHECK",json.dumps(engine.check),flush=True)
    except KeyboardInterrupt:print("Stopping",flush=True)
    finally:
        stop.set()
        for thread in threads:thread.join(timeout=5)
        sock.close();log.close()
        measurement=[r for r in traffic if origin<=r["api_call_monotonic_ns"]<end]
        summary=dict(run_id=run_id,primary_model=MODELS[0],feature_columns=FEATURES,ood_policy=OOD_POLICY,
                     windows=len(rows),operator_label=args.operator_label,errors=errors,calibration_source=calibration_source,
                     counters=dict(counters),generator_measurement_calls=len(measurement),
                     generator_replies=sum(r["reply_ok"] for r in measurement),
                     generator_timeouts=sum(r["timed_out"] for r in measurement),
                     ood_windows=sum(r["ood_status"]=="OUT OF DISTRIBUTION" for r in rows),
                     calibration_windows=sum(r["feature_status"]=="CALIBRATING" for r in rows),
                     predicted_windows=sum(r["prediction"] is not None for r in rows),
                     packet_counts=[r["packet_count_384"] for r in rows],
                     feature_source_sha256=hashlib.sha256((ROOT/"scripts/csi_viewer.py").read_bytes()).hexdigest(),
                     artifact_sha256={n:hashlib.sha256((ROOT/"models/baseline_v1"/f"Node1__A_CSI_only__{n}.joblib").read_bytes()).hexdigest() for n in MODELS})
        if args.operator_label:
            target=int(args.operator_label=="OCCUPIED")
            valid=[r for r in rows if r["prediction"] is not None]
            summary["operator_evaluation"]=dict(note="Live demo validation, not production accuracy; OOD diagnostics included separately",
                predicted_windows=len(valid),correct_fraction=sum(r["prediction"]==target for r in valid)/len(valid) if valid else None,
                confusion_matrix=[[sum(target==i and r["prediction"]==j for r in valid) for j in (0,1)] for i in (0,1)],
                median_confidence=float(np.median([r["confidence"] for r in valid])) if valid else None,
                prediction_changes=sum(a["prediction"]!=b["prediction"] for a,b in zip(valid,valid[1:])),
                in_range_windows=sum(r["ood_status"]=="IN_RANGE" for r in valid))
        (run/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
        print("SUMMARY",json.dumps(summary),flush=True)
    if errors:raise RuntimeError(str(errors))
if __name__=="__main__":
    with threadpool_limits(limits=1):main()
