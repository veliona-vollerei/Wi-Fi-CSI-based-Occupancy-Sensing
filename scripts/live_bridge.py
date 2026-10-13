"""Local callback bridge; no CSV polling, training, firmware writes or synthetic predictions."""
import asyncio, math, os, threading, time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Request, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
from threadpoolctl import threadpool_limits
import realtime_node1 as realtime

NAMES={0:"EMPTY",1:"OCCUPIED","KHÔNG CÓ NGƯỜI":"EMPTY","CÓ NGƯỜI":"OCCUPIED"}
TEXT={"EMPTY":"KHÔNG CÓ NGƯỜI","OCCUPIED":"CÓ NGƯỜI","CALIBRATING":"ĐANG THU TÍN HIỆU",
      "OOD":"TÍN HIỆU NGOÀI PHÂN BỐ","OFFLINE":"MẤT TÍN HIỆU","MODEL_ERROR":"MODEL ERROR","TRAFFIC_ERROR":"TRAFFIC ERROR"}
def clean(x):
    if isinstance(x,float) and not math.isfinite(x):return None
    if isinstance(x,dict):return {k:clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [clean(v) for v in x]
    return x
class Hub:
    def __init__(self):
        self.lock=threading.Lock();self.row=None;self.last_packet=None;self.last_window=None;self.error=None;self.sequence=0
    def window(self,row):
        with self.lock:self.row=clean(row.copy());self.last_window=time.monotonic();self.sequence+=1
    def status(self,event):
        with self.lock:
            if event["kind"]=="packet":self.last_packet=event["at"]
            elif event["kind"]=="error":self.error=event
    def snapshot(self,now=None):
        now=time.monotonic() if now is None else now
        with self.lock:
            r=(self.row or {}).copy();age=None if self.last_packet is None else max(0,now-self.last_packet)
            node_online=age is not None and age<6
            fresh=self.last_window is not None and now-self.last_window<6
            state="CALIBRATING"
            stable=NAMES.get(r.get("stable_state"));prediction=r.get("prediction")
            if self.error:state=self.error["state"]
            elif not node_online:state="OFFLINE"
            elif self.row and not fresh:state="OFFLINE"
            elif r.get("feature_status")!="OK" or r.get("packet_count_384",0)<24:state="CALIBRATING"
            elif r.get("ood_status")!="IN_RANGE":state="OOD"
            elif stable in ("EMPTY","OCCUPIED"):state=stable
            # Until 3 valid windows stabilize, show collecting, never invent EMPTY.
            reliable=state in ("EMPTY","OCCUPIED")
            diagnostics=fresh and node_online and r.get("feature_status")=="OK" and self.error is None
            return dict(app="wifi-csi-node1-live",timestamp=r.get("timestamp"),server_time=datetime.now(timezone.utc).isoformat(),
                sequence=self.sequence,node_id=1,state=state,display_state=TEXT[state],
                prediction=prediction if diagnostics else None,
                current_state=NAMES.get(prediction) if diagnostics else None,
                p_empty=r.get("p_empty") if diagnostics else None,p_occupied=r.get("p_occupied") if diagnostics else None,
                confidence=r.get("confidence") if diagnostics else None,
                stable_state=stable if reliable else None,
                packet_count_384=r.get("packet_count_384",0) if fresh else 0,
                packet_rate=r.get("packet_rate",0) if fresh else 0,
                ood_status=r.get("ood_status","NOT_CHECKED"),feature_status=r.get("feature_status","WAITING"),
                features={key:r.get(key) for key in realtime.FEATURES} if fresh else {},
                model="HistGradientBoostingClassifier",traffic={"target":"192.168.1.137","requested_rate":10},
                node_status="ONLINE" if node_online else "OFFLINE",last_packet_age_s=age,
                detail=self.error.get("detail") if self.error else None)
hub=Hub();stop=threading.Event();server=None
def worker():
    try:
        with threadpool_limits(limits=1):
            realtime.main(["--windows","1200","--pre-roll","0"],hub.window,hub.status,stop)
        if not stop.is_set():hub.status({"kind":"error","state":"MODEL_ERROR","detail":"Session ended; restart demo"})
    except Exception as e:
        hub.status({"kind":"error","state":"MODEL_ERROR","detail":str(e)})
@asynccontextmanager
async def lifespan(app):
    task=None
    if os.getenv("CSI_DISABLE_WORKER")!="1":
        task=threading.Thread(target=worker,name="csi-inference");task.start()
    yield
    stop.set()
    if task:await asyncio.to_thread(task.join,6)
app=FastAPI(lifespan=lifespan)
app.add_middleware(CORSMiddleware,allow_origins=["http://127.0.0.1:5174","http://localhost:5174"],allow_methods=["GET"],allow_headers=[])
@app.get("/api/status")
def status():return hub.snapshot()
@app.websocket("/ws")
async def stream(ws:WebSocket):
    origin=ws.headers.get("origin")
    if origin and origin not in ("http://127.0.0.1:5174","http://localhost:5174"):
        await ws.close(code=1008);return
    await ws.accept()
    try:
        while True:
            await ws.send_json(hub.snapshot());await asyncio.sleep(.25)
    except (WebSocketDisconnect,RuntimeError):pass
@app.post("/api/stop")
async def shutdown(request:Request):
    token=os.environ.get("CSI_STOP_TOKEN")
    if not token or request.headers.get("authorization")!="Bearer "+token:raise HTTPException(403)
    stop.set()
    if server:server.should_exit=True
    return {"stopping":True}
if __name__=="__main__":
    server=uvicorn.Server(uvicorn.Config(app,host="127.0.0.1",port=8765,log_level="warning"))
    server.run()
