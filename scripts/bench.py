"""USB bench logger with a local JSONL journal and loopback-only delivery."""
import argparse
from datetime import datetime, timezone
import json
import math
from urllib.request import Request, urlopen
from urllib.error import URLError


def packet(line):
    tick, x, y, z, temp = map(float, line.split(","))
    if not (0 <= tick < 2**32 and tick.is_integer() and -10 <= temp <= 60
            and all(math.isfinite(v) and abs(v) <= 4 for v in (x,y,z))):
        raise ValueError("Reading outside bench limits")
    return dict(machine_id="BENCH_01", timestamp=datetime.now(timezone.utc).isoformat(),
                is_simulated=False, persist_db=False,
                sensors=dict(uptime_ms=tick, ax_g=x, ay_g=y, az_g=z, ambient_c=temp))


def main():
    import serial
    args = argparse.ArgumentParser()
    args.add_argument("port")
    args.add_argument("--log", default="bench.jsonl")
    opts = args.parse_args()
    with serial.Serial(opts.port,115200,timeout=5) as port, open(opts.log,"a",encoding="utf8") as log:
        while True:
            line = port.readline()
            if not line:
                raise TimeoutError("No telemetry for 5 seconds")
            try:
                data = packet(line.decode("ascii").strip())
            except ValueError:
                print("Rejected frame",repr(line))
                continue
            body = json.dumps(data)
            print(body,file=log,flush=True)
            try:
                request = Request("http://127.0.0.1:8000/api/telemetry/ingest/",
                                  body.encode(), {"Content-Type":"application/json"})
                with urlopen(request,timeout=2) as result:
                    print(body,json.load(result)["status"])
            except (URLError, TimeoutError, ValueError, KeyError) as error:
                print("Local record saved. Delivery unconfirmed",error)


if __name__ == "__main__":
    main()
