"""Feedforward network in NumPy. Rows are samples: z = aW + b, a = f(z)."""
import numpy as np

EPS = 1e-12
ACT = {  # name: (f(z), f'(z) written in terms of z and a)
    "relu": (lambda z: np.maximum(z, 0), lambda z, a: (z > 0).astype(float)),
    "tanh": (np.tanh, lambda z, a: 1 - a**2),
    "sigmoid": (lambda z: 1 / (1 + np.exp(-np.clip(z, -500, 500))), lambda z, a: a * (1 - a)),
    "linear": (lambda z: z, lambda z, a: np.ones_like(z)),
    "softmax": (lambda z: (e := np.exp(z - z.max(1, keepdims=True))) / e.sum(1, keepdims=True), None),
}


def loss_fn(name, a, y):
    """Return (mean loss per sample, dL/da)."""
    n = len(y)
    p = np.clip(a, EPS, 1 - EPS)
    if name == "mse":
        return ((a - y) ** 2).mean(1).mean(), 2 * (a - y) / y.size
    if name == "bce":
        return -(y * np.log(p) + (1 - y) * np.log(1 - p)).mean(1).mean(), (p - y) / (p * (1 - p)) / y.size
    return -(y * np.log(p)).sum(1).mean(), -y / p / n  # cce


class Network:
    def __init__(self, sizes, hidden="tanh", output="sigmoid", loss="bce", seed=0, scale=1.0):
        if (output == "softmax") != (loss == "cce"):
            raise ValueError("softmax and cce must be used together")
        rng = np.random.default_rng(seed)
        gain = 2 if hidden == "relu" else 1
        self.W = [rng.normal(0, scale * np.sqrt(gain / i), (i, o)) for i, o in zip(sizes, sizes[1:])]
        self.b = [np.zeros(o) for o in sizes[1:]]
        self.acts = [hidden] * (len(self.W) - 1) + [output]
        self.loss = loss
        self.state = {}
        self.t = 0

    def forward(self, x):
        self.zs, self.outs = [], [x]
        for W, b, name in zip(self.W, self.b, self.acts):
            self.zs.append(self.outs[-1] @ W + b)
            self.outs.append(ACT[name][0](self.zs[-1]))
        return self.outs[-1]

    def backward(self, y):
        a = self.outs[-1]
        _, da = loss_fn(self.loss, a, y)
        dW, db = [None] * len(self.W), [None] * len(self.W)
        for i in reversed(range(len(self.W))):
            if self.acts[i] == "softmax":  # combined softmax + cross entropy
                delta = (a - y) / len(y)
            else:
                delta = da * ACT[self.acts[i]][1](self.zs[i], self.outs[i + 1])
            dW[i], db[i] = self.outs[i].T @ delta, delta.sum(0)
            da = delta @ self.W[i].T
        return dW, db

    def step(self, grads, opt="adam", lr=0.01):
        self.t += 1
        params = self.W + self.b
        for k, (p, g) in enumerate(zip(params, grads[0] + grads[1])):
            m, v = self.state.get(k, (0, 0))
            if opt == "sgd":
                p -= lr * g
            elif opt == "momentum":
                m = 0.9 * m + g
                p -= lr * m
            elif opt == "rmsprop":
                v = 0.9 * v + 0.1 * g**2
                p -= lr * g / (np.sqrt(v) + 1e-8)
            elif opt == "adam":
                m = 0.9 * m + 0.1 * g
                v = 0.999 * v + 0.001 * g**2
                p -= lr * (m / (1 - 0.9**self.t)) / (np.sqrt(v / (1 - 0.999**self.t)) + 1e-8)
            else:
                raise ValueError(opt)
            self.state[k] = (m, v)


def dataset(name, n=200, noise=0.1, seed=0):
    r = np.random.default_rng(seed)
    y = np.arange(n) % 2
    t = r.random(n)
    if name == "xor":
        x = r.uniform(-1, 1, (n, 2))
        y = ((x[:, 0] > 0) ^ (x[:, 1] > 0)).astype(int)
    elif name == "moons":
        a = np.pi * t
        x = np.c_[np.where(y, 1 - np.cos(a), np.cos(a)) - 0.5, np.where(y, 0.5 - np.sin(a), np.sin(a)) - 0.25] * 0.65
    elif name in ("circles", "spiral"):
        a = 2 * np.pi * t if name == "circles" else 3 * np.pi * t + np.pi * y
        rad = np.where(y, 0.4, 0.9) if name == "circles" else 0.1 + 0.9 * t
        x = np.c_[rad * np.cos(a), rad * np.sin(a)]
    else:  # gaussian
        x = np.where(y[:, None], 0.5, -0.5) + r.normal(0, 0.2, (n, 2))
    return x + r.normal(0, noise, (n, 2)), y[:, None].astype(float)
