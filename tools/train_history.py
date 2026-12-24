# /// script
# requires-python = ">=3.10,<3.14"
# dependencies = ["torch", "numpy"]
# ///
"""Train the tiny models of lecture 1 and export what they can remember.

    uv run tools/train_history.py     # about ten minutes on a laptop

The task: a model reads one of 8 symbols, then `gap` random noise symbols, and must name the first one. A new model is
trained from nothing for every gap, three times with different seeds. Writes public/data/history.json.
"""
import json, pathlib, time
import torch
import torch.nn as nn

OUT = pathlib.Path(__file__).resolve().parent.parent / "public" / "data" / "history.json"
KEYS, HIDDEN, STEPS, BATCH, SEEDS = 8, 32, 2000, 64, (0, 1, 2)
GAPS = (5, 10, 20, 30, 50)
torch.set_num_threads(4)


def batch(n, gap, g):
    x = torch.randint(KEYS, 2 * KEYS, (n, gap + 1), generator=g)
    key = torch.randint(0, KEYS, (n,), generator=g)
    x[:, 0] = key
    return x, key


class Recurrent(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.e, self.o = nn.Embedding(2 * KEYS, HIDDEN), nn.Linear(HIDDEN, KEYS)
        self.r = getattr(nn, kind)(HIDDEN, HIDDEN, batch_first=True)
        if kind == "LSTM":  # start by keeping the memory: the usual forget-gate bias of 1
            with torch.no_grad():
                self.r.bias_hh_l0[HIDDEN:2 * HIDDEN] = 1.0

    def read(self, x):
        return self.o(self.r(x)[0][:, -1])

    def forward(self, x):
        return self.read(self.e(x))


class Attention(nn.Module):
    """One head: the last token asks, every token answers. Positions are learned."""

    def __init__(self):
        super().__init__()
        self.e, self.p, self.o = nn.Embedding(2 * KEYS, HIDDEN), nn.Embedding(128, HIDDEN), nn.Linear(HIDDEN, KEYS)
        self.q, self.k, self.v = (nn.Linear(HIDDEN, HIDDEN) for _ in range(3))

    def forward(self, x):
        h = self.e(x) + self.p.weight[: x.shape[1]]
        a = (self.k(h) @ self.q(h[:, -1:]).transpose(1, 2) / HIDDEN**0.5).softmax(1)
        return self.o((a * self.v(h)).sum(1))


MODELS = {"rnn": lambda: Recurrent("RNN"), "lstm": lambda: Recurrent("LSTM"), "attention": Attention}


def train(name, gap, seed):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    model = MODELS[name]()
    opt = torch.optim.Adam(model.parameters(), 3e-3)
    for _ in range(STEPS):
        x, y = batch(BATCH, gap, g)
        loss = nn.functional.cross_entropy(model(x), y)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1)
        opt.step()
    with torch.no_grad():
        x, y = batch(2000, gap, g)
        return round(float((model(x).argmax(1) == y).float().mean()), 3)


def gradient(kind, length=30):
    """How much of the training signal reaches back: the gradient at each input of an untrained model, as a share of the
    gradient at the last input. Averaged over three seeds. Index 0 is the last token, 1 the one before it, and so on."""
    total = torch.zeros(length)
    for seed in SEEDS:
        torch.manual_seed(seed)
        g = torch.Generator().manual_seed(seed)
        model = Recurrent(kind)
        x, y = batch(256, length - 1, g)
        inputs = model.e(x).detach().requires_grad_()
        nn.functional.cross_entropy(model.read(inputs), y).backward()
        norm = inputs.grad.norm(dim=2).mean(0).flip(0)
        total += norm / norm[0]
    return [float(f"{v:.3g}") for v in total / len(SEEDS)]


def main():
    start = time.time()
    accuracy = {}
    for name in MODELS:
        accuracy[name] = []
        for gap in GAPS:
            accuracy[name].append([train(name, gap, seed) for seed in SEEDS])
            print(f"{name:9s} gap {gap:3d}  {accuracy[name][-1]}  {time.time() - start:.0f}s", flush=True)
    data = {"keys": KEYS, "hidden": HIDDEN, "steps": STEPS, "batch": BATCH, "seeds": len(SEEDS), "gaps": list(GAPS),
            "accuracy": accuracy, "gradient": {"rnn": gradient("RNN"), "lstm": gradient("LSTM")}}
    OUT.write_text(json.dumps(data, separators=(",", ":")))
    for kind, v in data["gradient"].items():
        print(kind, "gradient", [v[i] for i in (0, 1, 5, 10, 20, 29)])


if __name__ == "__main__":
    main()
