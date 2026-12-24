<div align="center">

# 🧠 NeuroLab

**An interactive neural network laboratory. Build, train and inspect networks in your browser.**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)
![React](https://img.shields.io/badge/React-20232A?logo=react&logoColor=61DAFB)
![TypeScript](https://img.shields.io/badge/TypeScript-3178C6?logo=typescript&logoColor=white)
![Tailwind](https://img.shields.io/badge/Tailwind-06B6D4?logo=tailwindcss&logoColor=white)

[Features](#-features) · [Quick start](#-quick-start) · [Architecture](#-architecture) · [The math](#-the-math) · [Tests](#-tests)

</div>

---

NeuroLab runs a neural network **written from scratch in NumPy** and streams its training to a React interface. The metrics, weights, gradients and decision boundaries you see come from real computations.

<!-- Add screenshots to docs/screenshots, then remove these comment markers.
| Playground | Network Battle |
|:---:|:---:|
| ![Playground](docs/screenshots/playground.png) | ![Network Battle](docs/screenshots/battle.png) |
-->

## ✨ Features

| | Feature | What you can do |
|:---:|---|---|
| 🎛️ | **Playground** | Train live on XOR, moons, circles, Gaussian and spiral data, with pause, resume and stop |
| 🔍 | **Neuron inspector** | See inputs, weights, bias, weighted sum, activation and weight gradients |
| 🧱 | **Architecture builder** | Edit hidden layers and neurons, or start from a preset |
| ⚔️ | **Network Battle** | Compare two networks on the same data and seed |
| 🧪 | **Failure Laboratory** | Reproduce vanishing and exploding gradients, overfitting, underfitting and learning rate problems |
| 📊 | **Experiments** | Save runs, compare them and export JSON or CSV |
| ✅ | **PyTorch check** | Compare the NumPy network with PyTorch from identical weights and batches |

## 🚀 Quick start

You need **Python 3.12** and **Node.js 22**.

**1. Backend**

```bash
cd backend
pip install -r requirements.txt
pip install -r requirements-torch.txt   # optional, for the PyTorch comparison
uvicorn app.main:app --reload
```

**2. Frontend**, in a second terminal

```bash
cd frontend
npm install
npm run dev
```

**3.** Open the address Vite prints, usually <http://localhost:5173>.

## 🏗 Architecture

```mermaid
flowchart LR
    UI[React + TypeScript] -- WebSocket /api/train --> API[FastAPI]
    UI -- POST /api/compare --> API
    API --> NN[NumPy network]
    API -.optional.-> PT[PyTorch]
    UI --> LS[(Browser storage)]
```

```text
neurolab/
├── backend/
│   ├── app/        # engine (nn.py), API (main.py), PyTorch comparison
│   └── tests/
├── frontend/src/   # React pages and visualizations
└── verify.py       # prints the Failure Laboratory results
```

## 📐 The math

| Step | Formula |
|---|---|
| Forward | `z = aW + b`, `a = f(z)` |
| Backward | `delta = dL/da · f′(z)`, `dW = a_prevᵀ delta`, `db = Σ delta` |
| SGD | `p -= lr·g` |
| Momentum | `m = 0.9m + g`, `p -= lr·m` |
| RMSprop | `v = 0.9v + 0.1g²`, `p -= lr·g / (√v + ε)` |
| Adam | running `m` and `v` with bias correction, `p -= lr·m̂ / (√v̂ + ε)` |

**Activations:** ReLU, sigmoid, tanh, softmax, linear. **Losses:** mean squared error, binary and categorical cross entropy.

## 🧪 Tests

```bash
cd backend && python -m pytest
cd frontend && npm test && npm run build
```

Backpropagation is checked against finite-difference gradients, and all four optimizers are compared with PyTorch.

## 🗺 Roadmap

- [ ] Step-by-step forward propagation
- [ ] Early stopping
- [ ] Accuracy, weight and activation charts
- [ ] Responsive and accessibility pass
- [ ] Docker and continuous integration
