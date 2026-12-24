import json, sys
sys.path.insert(0, "backend")
from fastapi.testclient import TestClient
from app.main import app
s = json.load(open("frontend/src/scenarios.json"))
for sc in s["list"]:
    for label, over in sc["runs"].items():
        with TestClient(app).websocket_connect("/api/train") as ws:
            ws.send_json(s["base"] | over)
            ms = []
            while not ms or not ms[-1].get("done"):
                ms.append(ws.receive_json())
                if "error" in ms[-1]: break
        for m in (ms[0], ms[-1]):
            if "error" in m: print(sc["name"], label, m); continue
            g = [f"{sum(v*v for r in d for v in r)**.5:.1e}" for d in m["dW"]]
            print(sc["name"], label, m["epoch"], *(round(m[k], 2) for k in ("loss","acc","valLoss","valAcc")), g)
