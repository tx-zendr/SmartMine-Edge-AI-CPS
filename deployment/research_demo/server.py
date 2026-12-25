"""Isolated offline replay. Only five pinned checkpoints, no upload or control endpoints."""
import os,sys,io,hashlib,json,time,platform,importlib.metadata
from datetime import datetime
from http.server import ThreadingHTTPServer,BaseHTTPRequestHandler
class DemoHTTP(ThreadingHTTPServer):
    allow_reuse_address=False
    allow_reuse_port=False
from pathlib import Path
from urllib.parse import urlsplit,parse_qs
base=Path(__file__).resolve().parent
bundle=Path(os.environ.get("SMARTMINE_ISOLATED_DEMO_DIR","").strip() or (base.parents[1]/"ml_staging/isolated_demo"))
PIN="ddf86b64ff6310fc657d6cf5a3d561aaadc48ff0d7ef328eeaae9db9847c4d99"
def verified(path):
    path=Path(path)
    if not (path/"manifest.json").exists():
        raise FileNotFoundError(f"Isolated demo bundle not found at {path}. Provision ml_staging/isolated_demo or set SMARTMINE_ISOLATED_DEMO_DIR.")
    def check(f,expected):
        target=path/f
        if not target.exists():raise FileNotFoundError("Missing bundle artifact: "+f)
        data=target.read_bytes()
        if hashlib.sha256(data).hexdigest()!=expected:raise RuntimeError("Bundle integrity failed: "+f)
        return data
    manifest=json.loads(check("manifest.json",PIN))
    return {f:check(f,h) for f,h in manifest.items()}
def runtime(path):
    data=verified(path)
    for name,v in json.loads(data["versions.json"]).items():
        actual=platform.python_version() if name=="python" else importlib.metadata.version(name)
        if actual!=v:raise RuntimeError("Version mismatch: "+name)
    import numpy as np,pandas as pd,joblib
    # Execute only the pinned adapter bytes. No ambient project or production imports.
    import types
    for file in ("motor_bands","candidate_api","edge_guard"):
        mod=types.ModuleType(file)
        sys.modules[file]=mod
        exec(compile(data[file+".py"],file+".py","exec"),mod.__dict__)
    from edge_guard import screen,shift,History
    models={k:joblib.load(io.BytesIO(data[k+".joblib"])) for k in ("motor","fuel","vibration","solid","liquid")}
    signals={k:np.load(io.BytesIO(data[k+".npy"]),allow_pickle=False) for k in ("1","16")}
    records=json.loads(data["cfg.json"])
    def run(q):
        if set(q)!={"sample","truck","road","lift","night","fault"}:raise ValueError("Missing or extra inputs")
        if q["sample"] not in signals or q["fault"] not in ("none","gap","axes","rate","missing"):raise ValueError("Unknown replay")
        start=time.perf_counter()
        fault=q["fault"]
        if fault=="missing":raise RuntimeError("Simulated motor outage")
        xyz=signals[q["sample"]]
        m=screen(models["motor"],xyz,("ay","ax","az") if fault=="axes" else ("ax","ay","az"),10000 if fault=="rate" else 20480)
        b=models["fuel"]
        row=[int(q["truck"]==k) for k in ("MT96L","RTH136","SKT105E")]+[int(q[k]) for k in ("road","lift","night")]
        fuel=float(shift(b,pd.DataFrame([row],columns=b["uniform"].feature_names_in_))[0][0])
        states=[History((None,models[k])) for k in ("vibration","solid","liquid")]
        points=[]
        for idx,(stamp,torque,*obs) in enumerate(records):
            if idx==30 and fault=="gap":continue
            second=int((datetime.fromisoformat(stamp)-datetime(2000,1,1)).total_seconds())
            pred=[s.step("CFG42",second,torque,v) for s,v in zip(states,obs)]
            points.append(dict(time=stamp,observed=obs,predicted=pred))
        return dict(motor=m,fuel=fuel,series=points,ms=round(1000*(time.perf_counter()-start),1))
    return run
class Handler(BaseHTTPRequestHandler):
    def reply(self,status,payload):
        body=payload if isinstance(payload,bytes) else json.dumps(payload,allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type",("text/html" if isinstance(payload,bytes) else "application/json")+"; charset=utf-8")
        self.send_header("Content-Length",str(len(body)))
        self.send_header("Cache-Control","no-store")
        self.send_header("X-Content-Type-Options","nosniff")
        self.send_header("Content-Security-Policy","default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'")
        self.end_headers()
        self.wfile.write(body)
    def log_message(self,*args):pass
    def do_GET(self):
        host="127.0.0.1:"+str(self.server.server_port)
        if self.headers.get("Host")!=host or self.headers.get("Origin","http://"+host)!="http://"+host:
            return self.reply(403,{"error":"Loopback only"})
        u=urlsplit(self.path)
        if u.path=="/":return self.reply(200,self.server.page)
        if u.path=="/health":return self.reply(200,{"mode":"isolated","models":5,"manifest":PIN})
        if u.path!="/replay":return self.reply(404,{"error":"Unknown endpoint"})
        try:
            params=parse_qs(u.query,strict_parsing=True,max_num_fields=6)
            result=self.server.run({k:v[0] for k,v in params.items()})
        except ValueError as exc:
            return self.reply(422,{"error":str(exc)[:100]})
        except Exception:
            return self.reply(503,{"error":"Model unavailable. Replay withheld."})
        self.reply(200,result)
def serve(path=bundle,port=8765):
    run=runtime(path)
    s=DemoHTTP(("127.0.0.1",port),Handler)
    s.run=run
    s.page=(base/"index.html").read_bytes()
    return s
if __name__=="__main__":
    with serve() as http:
        print("SmartMine research demo http://127.0.0.1:8765/",flush=True)
        try:http.serve_forever()
        except KeyboardInterrupt:pass
