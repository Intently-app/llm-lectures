# /// script
# requires-python = ">=3.10,<3.14"
# dependencies = ["torch", "transformers", "numpy"]
# ///
"""Measure a real mixture-of-experts model for lecture 12.

    uv run tools/export_granite_moe.py

The model is ibm-granite/granite-3.0-1b-a400m-instruct (Apache-2.0, about 2.7 GB): 32 experts in each block, 8 of them
used for each token. Writes public/data/moe.json and prints the facts quoted in the notes.
"""
import json, pathlib
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

NAME, REVISION = "ibm-granite/granite-3.0-1b-a400m-instruct", "ffec3c35bdfd97a06f0b4cd5fcc92cd9b1584445"
SENTENCE = "She sat on the river bank, then walked to the bank for money."
SHOWN = 11  # the block whose routing is drawn (counted from 0)
# Plain text of three kinds, written for this lecture, to see how often each expert is used.
SAMPLE = {
    "story": "The old lighthouse keeper climbed the stairs every evening and lit the lamp. From the top he could see the boats coming home, their sails grey against the water. His daughter waited below with bread and soup, and they ate without saying much. When winter came the storms were long, and he slept in a chair by the window so that he would hear the bell. Nobody in the village remembered a night when the light had failed.",
    "code": "def merge_sorted(left, right):\n    result = []\n    i = j = 0\n    while i < len(left) and j < len(right):\n        if left[i] <= right[j]:\n            result.append(left[i])\n            i += 1\n        else:\n            result.append(right[j])\n            j += 1\n    result.extend(left[i:])\n    result.extend(right[j:])\n    return result\n",
    "maths": "Let n be a positive integer. The sum of the first n integers is n(n + 1) / 2. To prove this by induction, note that the case n = 1 gives 1 = 1. Assume the formula holds for n. Adding n + 1 to both sides gives n(n + 1) / 2 + n + 1, which equals (n + 1)(n + 2) / 2. Therefore the formula holds for n + 1, and so for every positive integer.",
}
OUT = pathlib.Path(__file__).resolve().parent.parent / "public" / "data" / "moe.json"

torch.set_num_threads(4)
tok = AutoTokenizer.from_pretrained(NAME, revision=REVISION)
model = AutoModelForCausalLM.from_pretrained(NAME, revision=REVISION, use_safetensors=True, dtype=torch.float32).eval()
cfg = model.config
E, K, L = cfg.num_local_experts, cfg.num_experts_per_tok, cfg.num_hidden_layers

scores = {}
for l, block in enumerate(model.model.layers):
    # The router returns its scores for all experts first.
    block.block_sparse_moe.router.register_forward_hook(lambda m, i, o, l=l: scores.__setitem__(l, o[0].detach().float()))


def route(text):
    """For every block: the experts chosen for each token, best first, and their gate weights."""
    ids = tok(text, return_tensors="pt").input_ids
    with torch.no_grad():
        model(input_ids=ids, use_cache=False)
    picks = []
    for l in range(L):
        top, index = scores[l].reshape(-1, E).topk(K, dim=-1)
        picks.append((index, top.softmax(-1)))
    return [tok.decode([i]) for i in ids[0].tolist()], picks


tokens, picks = route(SENTENCE)
sample = {k: route(v) for k, v in SAMPLE.items()}


def loads(parts, l):
    """The share of tokens that use each expert of block l."""
    index = torch.cat([p[1][l][0] for p in parts])
    return [round(float((index == e).any(-1).float().mean()), 4) for e in range(E)]


def repeats(l):
    """Of neighbouring tokens, the share with the same best expert."""
    same = total = 0
    for _, p in sample.values():
        first = p[l][0][:, 0]
        same += int((first[1:] == first[:-1]).sum())
        total += len(first) - 1
    return same / total


def by_load(l):
    """What repeats(l) would be if each token chose without regard to its neighbour, with the same experts as busy."""
    first = torch.cat([p[l][0][:, 0] for _, p in sample.values()])
    return float(((torch.bincount(first, minlength=E).float() / len(first)) ** 2).sum())


PATH = 4  # the token whose experts are drawn in every block: "river"
banks = [i for i, t in enumerate(tokens) if t.strip() == "bank"]
assert len(banks) == 2
shared = [len(set(picks[l][0][banks[0]].tolist()) & set(picks[l][0][banks[1]].tolist())) for l in range(L)]
total = sum(p.numel() for p in model.parameters())
experts = sum(p.numel() for n, p in model.named_parameters() if "block_sparse_moe" in n and "router" not in n)
data = {
    "model": NAME, "layers": L, "experts": E, "used": K, "hidden": cfg.hidden_size, "expertHidden": cfg.intermediate_size,
    "params": total, "expertParams": experts, "activeParams": total - experts * (E - K) // E,
    "text": SENTENCE, "tokens": tokens, "shown": SHOWN,
    # [token][slot] = [expert, gate weight], in the shown block
    "picks": [[[int(e), round(float(g), 4)] for e, g in zip(i, w)] for i, w in zip(*picks[SHOWN])],
    "banks": banks, "shared": shared,
    "pathToken": PATH, "path": [sorted(int(e) for e in picks[l][0][PATH]) for l in range(L)],
    "load": {k: loads([v], SHOWN) for k, v in sample.items()} | {"all": loads(list(sample.values()), SHOWN)},
    "sampleTokens": sum(len(t) for t, _ in sample.values()),
    "repeats": [round(repeats(l), 4) for l in range(L)],
    "repeatsByLoad": [round(by_load(l), 4) for l in range(L)],
}
OUT.write_text(json.dumps(data, separators=(",", ":")))
print({k: data[k] for k in ("params", "expertParams", "activeParams", "sampleTokens", "banks")})
print(tokens)
print("banks share, per block:", shared)
print("load, shown block:", data["load"])
print("same best expert as the neighbour, per block:", data["repeats"])
print("expected from load alone:", data["repeatsByLoad"])
