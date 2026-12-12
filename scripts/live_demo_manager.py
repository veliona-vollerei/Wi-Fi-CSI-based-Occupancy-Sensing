"""Own exactly the API and Vite processes started by this launcher."""
import json,os,secrets,shutil,socket,subprocess,sys,time,urllib.request,msvcrt
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"analysis/live_demo"
def control(message):
    try:
        with socket.create_connection(("127.0.0.1",8764),timeout=2) as s:
            s.sendall(message.encode());return s.recv(1024).decode()
    except OSError:return None
def supervise():
    OUT.mkdir(parents=True,exist_ok=True)
    instance_lock=(OUT/"supervisor.lock").open("a+b")
    instance_lock.seek(0);msvcrt.locking(instance_lock.fileno(),msvcrt.LK_NBLCK,1)
    listener=socket.socket();listener.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1);listener.bind(("127.0.0.1",8764));listener.listen();listener.settimeout(1)
    children=[];handles=[];token=secrets.token_hex(24)
    try:
        for port in (8765,5174):
            with socket.socket() as probe:
                probe.settimeout(.5)
                if probe.connect_ex(("127.0.0.1",port))==0:raise RuntimeError(f"Port {port} already has a listener")
        env=dict(os.environ,CSI_STOP_TOKEN=token,PYTHONUNBUFFERED="1",OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
        commands = [([sys.executable, str(ROOT / "scripts/live_bridge.py")], ROOT, "backend")]
        node_bin = shutil.which("node")
        if node_bin:
            commands.append(([node_bin, str(ROOT / "wifi_csi_3d_demo/node_modules/vite/bin/vite.js"), "--host", "0.0.0.0", "--port", "5174", "--strictPort"], ROOT / "wifi_csi_3d_demo", "web"))
        for cmd, cwd, name in commands:
            f = (OUT / (name + ".log")).open("a", encoding="utf-8")
            handles.append(f)
            children.append(subprocess.Popen(cmd, cwd=cwd, env=env, stdout=f, stderr=subprocess.STDOUT,
                                             stdin=subprocess.DEVNULL, creationflags=subprocess.CREATE_NO_WINDOW))
        proc_data = {"supervisor": os.getpid(), "api": children[0].pid}
        if len(children) > 1:
            proc_data["web"] = children[1].pid
        (OUT / "processes.json").write_text(json.dumps(proc_data), encoding="utf-8")
        running=True
        while running and all(p.poll() is None for p in children):
            try:
                conn,_=listener.accept()
                with conn:
                    conn.settimeout(2);message=conn.recv(64).decode()
                    running=message!="STOP";conn.sendall(b"STOPPING" if not running else b"RUNNING")
            except socket.timeout:pass
    finally:
        try:
            req=urllib.request.Request("http://127.0.0.1:8765/api/stop",data=b"",headers={"Authorization":"Bearer "+token},method="POST")
            urllib.request.urlopen(req,timeout=3).close()
        except Exception:pass
        for i,p in enumerate(children):
            if i==0:
                try:p.wait(timeout=10)
                except subprocess.TimeoutExpired:p.terminate()
            elif p.poll() is None:p.terminate()
            try:p.wait(timeout=5)
            except subprocess.TimeoutExpired:p.kill();p.wait()
        for h in handles:h.close()
        listener.close();instance_lock.close()
def main():
    command=sys.argv[1] if len(sys.argv)>1 else "start"
    if command=="--supervise":return supervise()
    if command=="stop":
        response=control("STOP")
        if not response:print("Demo is not running");return
        for _ in range(40):
            if control("STATUS") is None:print("Demo stopped");return
            time.sleep(.5)
        raise RuntimeError("Shutdown still pending; inspect logs")
    if control("STATUS"):print("Demo already running: http://127.0.0.1:5174");return
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/"launcher.log").open("a") as log:
        child = subprocess.Popen([sys.executable, __file__, "--supervise"], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                 stdin=subprocess.DEVNULL, creationflags=subprocess.CREATE_NO_WINDOW)
    for _ in range(40):
        if child.poll() is not None:
            raise RuntimeError("Startup failed; see analysis/live_demo/launcher.log")
        try:
            status = json.load(urllib.request.urlopen("http://127.0.0.1:8765/api/status", timeout=1))
            if status.get("app") == "wifi-csi-node1-live":
                web_url = "http://127.0.0.1:5174" if shutil.which("node") else "http://127.0.0.1:8765"
                print(f"3D Demo: {web_url}")
                print("API: http://127.0.0.1:8765/api/status")
                return
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError("API startup timeout; see analysis/live_demo/backend.log")
if __name__=="__main__":main()
