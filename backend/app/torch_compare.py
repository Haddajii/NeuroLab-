"""Train the NumPy and PyTorch networks from identical weights on identical batches."""
import numpy as np
import torch

from app.nn import Network, dataset, loss_fn


def compare(data, layers, activation, optimizer, lr, epochs, seed):
    x, y = dataset(data, seed=seed)
    net = Network([2, *layers, 1], activation, seed=seed)
    W = [torch.tensor(w.copy(), requires_grad=True) for w in net.W]
    b = [torch.tensor(v.copy(), requires_grad=True) for v in net.b]
    make = {
        "sgd": lambda p: torch.optim.SGD(p, lr),
        "momentum": lambda p: torch.optim.SGD(p, lr, momentum=0.9),
        "rmsprop": lambda p: torch.optim.RMSprop(p, lr, alpha=0.9),
        "adam": lambda p: torch.optim.Adam(p, lr),
    }
    opt = make[optimizer](W + b)
    xt, yt = torch.tensor(x), torch.tensor(y)
    rng = np.random.default_rng(seed)
    history = []
    for _ in range(epochs):
        order = rng.permutation(len(x))
        for s in range(0, len(x), 16):
            j = order[s : s + 16]
            net.forward(x[j])
            net.step(net.backward(y[j]), optimizer, lr)
            a = xt[j]
            for i, (w, v) in enumerate(zip(W, b)):
                a = a @ w + v
                a = torch.sigmoid(a) if i == len(W) - 1 else getattr(torch, activation)(a)
            opt.zero_grad()
            torch.nn.functional.binary_cross_entropy(a, yt[j]).backward()
            opt.step()
        with torch.no_grad():
            a = xt
            for i, (w, v) in enumerate(zip(W, b)):
                a = a @ w + v
                a = torch.sigmoid(a) if i == len(W) - 1 else getattr(torch, activation)(a)
            history.append([float(loss_fn("bce", net.forward(x), y)[0]), float(loss_fn("bce", a.numpy(), y)[0])])
    diff = max(float(np.abs(p - q.detach().numpy()).max()) for p, q in zip(net.W + net.b, W + b))
    return {"history": history, "maxWeightDifference": diff}
