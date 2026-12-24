import numpy as np
import pytest
from fastapi.testclient import TestClient
from app.main import app
from app.nn import Network, dataset


@pytest.mark.parametrize("hidden", ["tanh", "sigmoid", "relu", "linear"])
@pytest.mark.parametrize("output,loss", [("sigmoid", "bce"), ("linear", "mse"), ("softmax", "cce")])
def test_gradients_match_finite_differences(hidden, output, loss):
    from app.nn import loss_fn
    x = np.random.default_rng(1).normal(size=(5, 2))
    y = np.eye(2)[[0, 1, 0, 1, 1]]
    net = Network([2, 3, 2], hidden, output, loss)
    net.forward(x)
    dW, db = net.backward(y)
    for p, g in zip(net.W + net.b, dW + db):
        for i in np.ndindex(p.shape):
            old = p[i]
            p[i] = old + 1e-6
            hi = loss_fn(loss, net.forward(x), y)[0]
            p[i] = old - 1e-6
            lo = loss_fn(loss, net.forward(x), y)[0]
            p[i] = old
            assert g[i] == pytest.approx((hi - lo) / 2e-6, abs=1e-5)


@pytest.mark.parametrize("opt", ["sgd", "momentum", "adam", "rmsprop"])
def test_every_optimizer_reduces_loss(opt):
    from app.nn import loss_fn
    x, y = dataset("gaussian")
    net = Network([2, 4, 1])
    first = loss_fn("bce", net.forward(x), y)[0]
    for _ in range(50):
        net.forward(x)
        net.step(net.backward(y), opt, 0.01)
    assert loss_fn("bce", net.forward(x), y)[0] < first


def test_websocket_trains_to_completion():
    with TestClient(app).websocket_connect("/api/train") as ws:
        ws.send_json({"epochs": 5})
        msg = ws.receive_json()
        while not msg["done"]:
            msg = ws.receive_json()
        assert msg["epoch"] == 5 and len(msg["grid"]) == 900
