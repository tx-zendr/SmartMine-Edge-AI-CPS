"""Exercise real model outputs via HTTP and generate standalone snapshots."""
import sys,threading,http.client,json,shutil,tempfile,io,itertools,math
from urllib.parse import urlencode
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from server import serve,bundle,verified,base,Handler
class Memory:
    def __init__(self,request):
        self.request=request
        self.response=bytearray()
    def makefile(self,*args):return io.BytesIO(self.request)
    def sendall(self,b):self.response.extend(b)
    def settimeout(self,s):pass
def verify():
    if not (bundle / "manifest.json").exists():
        raise SystemExit(
            f"Isolated demo bundle not provisioned at {bundle}. "
            "Set SMARTMINE_ISOLATED_DEMO_DIR or run scripts/provision_assets.py --private-assets <path_to_Private-Assets>."
        )
    with tempfile.TemporaryDirectory(dir=bundle.parent) as tmp:
        folder=Path(tmp)/"demo"
        shutil.copytree(bundle,folder)
        artifact=folder/"motor.joblib"
        with artifact.open("ab") as f:f.write(b"probe")
        try:verified(folder)
        except RuntimeError:pass
        else:raise AssertionError("bad model accepted")
        artifact.rename(folder/"absent")
        try:verified(folder)
        except FileNotFoundError:pass
        else:raise AssertionError("missing model accepted")
    print("Startup integrity checks passed",flush=True)
    with serve(port=0) as app:
        thread=threading.Thread(target=app.serve_forever,daemon=True)
        thread.start()
        url="127.0.0.1:"+str(app.server_port)
        def get(path,origin=None):
            if "--offline" in sys.argv:
                headers=("Origin: "+origin+"\r\n") if origin else ""
                mem=Memory(("GET "+path+" HTTP/1.0\r\nHost: "+url+"\r\n"+headers+"\r\n").encode())
                Handler(mem,("127.0.0.1",1),app)
                h,b=bytes(mem.response).split(b"\r\n\r\n",1)
                return int(h.split()[1]),b
            c=http.client.HTTPConnection("127.0.0.1",app.server_port,timeout=5)
            c.request("GET",path,headers={"Origin":origin} if origin else {})
            r=c.getresponse()
            return r.status,r.read()
        assert get("/")[1]==app.page
        assert get("/health","http://example.invalid")[0]==403
        assert json.loads(get("/health")[1])["models"]==5
        assert get("/motor.joblib")[0]==404
        print("HTTP handler passed", "in-memory" if "--offline" in sys.argv else "loopback",flush=True)
        samples={}
        defaults=dict(sample="1",truck="RTH136",road="1",lift="110",night="0",fault="none")
        def test(code=200,**kw):
            q=urlencode(defaults|kw)
            status,b=get("/replay?"+q)
            a=json.loads(b)
            assert status==code,(q,status,a.get("error"))
            if code!=200:assert list(a)==["error"]
            samples[q]=dict(status=status,data=a)
            return a
        a=test()
        assert math.isclose(a["motor"]["margin"],1.2414097623421083,abs_tol=1e-7)
        assert len(a["series"])==60 and a["series"][0]["predicted"]==[None]*3
        assert all(math.isfinite(x) for p in a["series"][1:] for x in p["predicted"])
        print("default",a["motor"],a["fuel"],a["series"][-1],flush=True)
        gap=test(fault="gap")["series"]
        assert len(gap)==59 and gap[30]["predicted"]==[None]*3 and gap[31]["predicted"][0]!=None
        test(422,fault="rate")
        test(422,fault="axes")
        test(503,fault="missing")
        test(422,night="4")
        test(422,sample="29")
        assert test()["series"]==a["series"]
        print("Fault injection, hold and recovery passed",flush=True)
        # All five supported routes, two shifts and both motor signals.
        for sample,truck,road,lift,night in itertools.product(["1","16"],["RTH136","MT96L","SKT105E"],["1","3"],["95","110"],["0","1"]):
            valid=(truck,road,lift) in {("MT96L","1","110"),("MT96L","3","110"),("SKT105E","1","110"),("RTH136","1","95"),("RTH136","1","110")}
            b=test(200 if valid else 422,sample=sample,truck=truck,road=road,lift=lift,night=night)
            if valid:
                assert b["fuel"]>0 and b["motor"]["screen_positive"]==(sample=="1")
                assert b["series"]==a["series"]
                if sample=="16":assert math.isclose(b["motor"]["margin"],-.34397210050927773,abs_tol=1e-7)
        print("48 combinations passed: 20 supported, 28 withheld",flush=True)
        app.shutdown()
    export(samples)
def export(samples):
    page=(base/"index.html").read_text(encoding="utf8")
    scenarios={}
    for key,v in samples.items():
        if v["status"]==200:
            row=v["data"]
            points=row.pop("series")
            scenarios["gap" if len(points)==59 else "none"]=points
    replacement="""const {sample,truck,road,lift,night,fault}=Object.fromEntries(params)
 const q=new URLSearchParams({sample,truck,road,lift,night,fault:'none'})

 if(fault==='axes'||fault==='rate')throw Error('unsupported acquisition')
 if(fault==='missing')throw Error('Model unavailable. Replay withheld.')
 const snap=cache[q.toString()]
 if(!snap)throw Error('Unknown replay')
 const req={ok:snap.status===200},r={...snap.data,series:series[fault]}"""
    page=page.replace("const req=await fetch('/replay?'+params),r=await req.json()",replacement)
    page=page.replace("const el=id", "const cache="+json.dumps(samples)+",series="+json.dumps(scenarios)+";const el=id")
    page=page.replace("Isolated demo · Replay only","Offline · Saved results").replace("Five research models on recorded data.","Recorded outputs from five research models. No live inference.").replace("+' ms on host'","+' ms in recorded run'").replace("Run replay","Show replay")
    assert "fetch(" not in page
    (bundle/"SmartMine-demo.html").write_text(page,encoding="utf8")
    print("Snapshot exported",flush=True)
if __name__=="__main__":verify()
