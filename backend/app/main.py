import asyncio
import time
from typing import Literal

import numpy as np
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field, ValidationError

from app.nn import Network, dataset, loss_fn

app = FastAPI(title="NeuroLab API")
g = np.linspace(-1.2, 1.2, 30)
GRID = np.array([[a, b] for b in g[::-1] for a in g])


class Config(BaseModel):
    data: Literal["xor", "moons", "circles", "gaussian", "spiral"] = "xor"
    layers: list[int] = Field([4, 4], max_length=4)
    activation: Literal["tanh", "relu", "sigmoid"] = "tanh"
    optimizer: Literal["sgd", "momentum", "adam", "rmsprop"] = "adam"
    lr: float = Field(0.03, gt=0, le=100)
    epochs: int = Field(300, ge=1, le=5000)
    batch: int = Field(16, ge=1, le=500)
    noise: float = Field(0.08, ge=0, le=1)
    samples: int = Field(200, ge=10, le=500)
    seed: int = Field(0, ge=0)
    scale: float = Field(1, gt=0, le=20)


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.websocket("/api/train")
async def train(ws: WebSocket):
    await ws.accept()
    try:
        c = Config(**await ws.receive_json())
        if not all(1 <= n <= 8 for n in c.layers):
            raise ValueError("Use 1 to 8 neurons per layer")
        x, y = dataset(c.data, c.samples, c.noise, c.seed)
        rng = np.random.default_rng(c.seed)
        order = rng.permutation(len(x))
        x, y = x[order], y[order]
        cut = int(0.8 * len(x))
        net = Network([2, *c.layers, 1], c.activation, seed=c.seed, scale=c.scale)
        seconds = 0.0
        paused = False
        command = asyncio.create_task(ws.receive_json())
        command.add_done_callback(lambda t: t.cancelled() or t.exception())
        every = max(1, c.epochs // 100)
        epoch = 0
        while epoch < c.epochs:
            if command.done() or paused:
                cmd = (await command).get("cmd")
                if cmd == "stop":
                    break
                paused = cmd == "pause"
                command = asyncio.create_task(ws.receive_json())
                continue
            began = time.perf_counter()
            idx = rng.permutation(cut)
            for s in range(0, cut, c.batch):
                j = idx[s : s + c.batch]
                net.forward(x[j])
                net.step(net.backward(y[j]), c.optimizer, c.lr)
            seconds += time.perf_counter() - began
            epoch += 1
            if epoch % every == 0 or epoch == c.epochs:
                stats = []
                for xs, ys in ((x[:cut], y[:cut]), (x[cut:], y[cut:])):
                    p = net.forward(xs)
                    stats += [float(loss_fn("bce", p, ys)[0]), float(((p > 0.5) == ys).mean())]
                net.forward(x[:cut])
                dW, db = net.backward(y[:cut])
                if not np.isfinite(stats).all():
                    raise ValueError("Training diverged. Lower the learning rate")
                await ws.send_json({
                    "epoch": epoch, "seconds": seconds, "done": epoch == c.epochs,
                    "loss": stats[0], "acc": stats[1], "valLoss": stats[2], "valAcc": stats[3],
                    "W": [w.tolist() for w in net.W], "b": [b.tolist() for b in net.b],
                    "dW": [d.tolist() for d in dW],
                    "grid": net.forward(GRID).ravel().round(3).tolist(),
                    "points": np.c_[x, y, np.arange(len(x)) >= cut].tolist(),
                })
            await asyncio.sleep(0.005)
        command.cancel()
        await ws.close()
    except WebSocketDisconnect:
        pass
    except (ValueError, ValidationError) as e:
        await ws.send_json({"error": str(e)})
        await ws.close()


@app.post("/api/compare")
def compare_frameworks(c: Config):
    if not all(1 <= n <= 8 for n in c.layers):
        raise HTTPException(422, "Use 1 to 8 neurons per layer")
    try:
        from app.torch_compare import compare
    except ImportError:
        raise HTTPException(501, "PyTorch is not installed. Run: pip install -r requirements-torch.txt")
    return compare(c.data, c.layers, c.activation, c.optimizer, c.lr, min(c.epochs, 200), c.seed)
