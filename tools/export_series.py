# /// script
# requires-python = ">=3.10,<3.14"
# dependencies = ["torch", "transformers", "numpy", "huggingface_hub"]
# ///
"""Export the real GPT-2 numbers used by lectures 0, 2, 3, 7, 8 and 9.

    uv run tools/export_series.py                  # everything
    uv run tools/export_series.py mlp sampling     # some of it

Writes public/data/{tokens,embeddings,mlp,sampling,overview}.json and sampling-scores.bin, and prints the facts quoted in the notes.
"""
import json, math, pathlib, sys
import torch
from huggingface_hub import hf_hub_download
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

OUT = pathlib.Path(__file__).resolve().parent.parent / "public" / "data"
SENTENCE = "The small robot climbed the old tower. The small robot climbed the old"
torch.set_num_threads(2)
tok = GPT2TokenizerFast.from_pretrained("gpt2")
model = GPT2LMHeadModel.from_pretrained("gpt2", attn_implementation="eager").eval()
g = model.transformer
wte, wpe = g.wte.weight.detach(), g.wpe.weight.detach()
one = lambda s: tok(s).input_ids
r = lambda x, n=4: [r(v, n) for v in x] if isinstance(x, list) else round(float(x), n)

def save(name, data):
    path = OUT / f"{name}.json"
    path.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")))
    print(f"\n== {path.name} {path.stat().st_size // 1024} KB")

def tokens():
    """Lecture 2: tokens"""
    merges = [tuple(l.split(" ")) for l in open(hf_hub_download("gpt2", "merges.txt"), encoding="utf8").read().split("\n")[1:] if l]
    rank = {m: i for i, m in enumerate(merges)}
    def bpe(word):
        parts, steps = list(word.replace(" ", "Ġ")), []
        while len(parts) > 1:
            best = min(range(len(parts) - 1), key=lambda i: rank.get((parts[i], parts[i + 1]), math.inf))
            pair = (parts[best], parts[best + 1])
            if pair not in rank:
                break
            i = 0  # merge every occurrence of this pair, left to right
            while i < len(parts) - 1:
                if (parts[i], parts[i + 1]) == pair:
                    parts[i:i + 2] = ["".join(pair)]
                    steps.append({"at": i, "a": pair[0].replace("Ġ", " "), "b": pair[1].replace("Ġ", " "), "rank": rank[pair] + 1})
                i += 1
        assert parts == tok.tokenize(word), (parts, tok.tokenize(word))
        return {"word": word, "steps": steps, "tokens": [p.replace("Ġ", " ") for p in parts], "ids": one(word)}
    examples = ["robot", " robot", "Robot", " robots", "3.14159", " 2026", " tokenization", " antidisestablishmentarianism"]
    languages = [("English", "The robot climbed the tower."), ("German", "Der Roboter kletterte auf den Turm."), ("Hindi", "रोबोट टॉवर पर चढ़ गया।")]
    data = {
        "vocab": len(tok), "merges": len(merges), "word": bpe(" tokenization"),
        "sentence": [{"text": tok.decode([i]), "id": i} for i in one("The small robot climbed the old tower")],
        "examples": [{"text": e, "tokens": [tok.decode([i]) for i in one(e)], "ids": one(e)} for e in examples],
        "languages": [{"name": n, "text": t, "chars": len(t), "bytes": len(t.encode()), "tokens": len(one(t))} for n, t in languages],
    }
    rows = lambda items: [{"text": t, "tokens": [tok.decode([i]) for i in one(t)], "ids": one(t), "bytes": list(t.encode()), "lens": [len(x) for x in tok.convert_ids_to_tokens(one(t))]} for t in items]
    data["sets"] = {
        "shapes": rows([" robot", "robot", " Robot", " ROBOT", " robots"]),
        "numbers": rows([" 7", " 2026", " 1000000", " 3.14159", " 12345678"]),
        "bytes": rows(["a", "é", "ह", "🤖"]),
        "letters": rows([" strawberry", "strawberry", " SolidGoldMagikarp"]),
    }
    paragraph = ("A language model never sees letters or words. It sees a list of numbers, and each number stands for a piece "
                 "of text. Common words are a single piece. Rare words are built from several pieces, and every piece costs "
                 "time and memory, so the way text is cut matters more than it seems.")
    data["paragraph"] = {"text": paragraph, "bytes": len(paragraph.encode()), "words": len(paragraph.split()), "tokens": len(one(paragraph))}
    data["end"] = {"id": tok.eos_token_id, "text": tok.eos_token}
    save("tokens", data)
    print(data["word"], *data["sentence"], *data["examples"], *data["languages"], len(merges), sep="\n  ")

def embeddings():
    """Lecture 3: embeddings and position"""
    def pca(x, k=3):
        c = x - x.mean(0)
        _, s, v = torch.linalg.svd(c, full_matrices=False)
        return c @ v[:k].T, (s[:k] ** 2 / (s ** 2).sum())
    groups = {
        "animals": "dog cat horse cow pig sheep bird fish lion wolf bear rabbit", "numbers": "one two three four five six seven eight nine ten twenty hundred",
        "countries": "France Germany Italy Spain India China Japan Brazil Canada Egypt Kenya Mexico", "colours": "red blue green yellow orange purple pink brown black white grey gold",
        "actions": "walked climbed jumped opened closed carried pushed pulled wrote read built broke",
    }
    words, labels = [], []
    for name, ws in groups.items():
        for w in ws.split():
            ids = one(" " + w)
            assert len(ids) == 1, w
            words.append((w, ids[0])); labels.append(name)
    X = wte[[i for _, i in words]]
    P, ev = pca(X)
    P = P / P.abs().max()
    unit = X / X.norm(dim=1, keepdim=True)
    nn = (unit @ unit.T - 2 * torch.eye(len(words))).argmax(1)
    same = sum(labels[i] == labels[j] for i, j in enumerate(nn.tolist())) / len(words)
    W = wte / wte.norm(dim=1, keepdim=True)
    near = (W @ W[one(" robot")[0]]).topk(9)
    every = wte / wte.norm(dim=1, keepdim=True)
    typical = float((every.sum(0).double().square().sum() - len(every)) / (len(every) * (len(every) - 1)))  # mean cosine of two different tokens
    W3, evp = pca(wpe)
    W3 = W3 / W3.abs().max()
    ids = one("The small robot climbed the old tower")
    data = {
        "groups": list(groups), "words": [{"w": w, "g": labels[i], "p": r(P[i].tolist(), 3)} for i, (w, _) in enumerate(words)],
        "nearest": [{"token": tok.decode([int(i)]), "cos": r(v, 3)} for v, i in list(zip(*near))[1:]],
        "tokens": [tok.decode([i]) for i in ids], "ids": ids,
        "wte": r(wte[ids][:, :24].tolist(), 3), "wpe": r(wpe[:len(ids), :24].tolist(), 3),
        "sameGroup": r(same), "typicalCos": r(typical), "positions": r(W3[::4].tolist(), 3), "positionVariance": r(evp.tolist(), 3), "wordVariance": r(ev.tolist(), 3),
    }
    print("  nearest neighbour in the same group:", round(same, 2), "| word variance", data["wordVariance"], "| position variance", data["positionVariance"])
    print("  near robot:", data["nearest"], "\n  mean |wte|", round(wte.norm(dim=1).mean().item(), 2), "mean |wpe|", round(wpe.norm(dim=1).mean().item(), 2))
    # Without positions, does order matter? Swap two words and compare the outputs of layer 0 attention without a mask.
    def layer0(order, position):
        e = wte[order].clone()
        if position: e += wpe[:len(order)]
        a = g.h[0].attn; x = g.h[0].ln_1(e); q, k, v = a.c_attn(x).split(768, -1)
        sh = lambda t: t.view(len(order), 12, 64).transpose(0, 1)
        z = (sh(q) @ sh(k).transpose(1, 2) / 8).softmax(-1) @ sh(v)
        return a.c_proj(z.transpose(0, 1).reshape(len(order), 768))
    # The last word sees every word before it, so the causal mask changes nothing for it.
    with torch.no_grad():
        A, B = one(" dog bites man again"), one(" man bites dog again")
        assert len(A) == len(B) == 4
        data["order"] = {"a": [tok.decode([i]) for i in A], "b": [tok.decode([i]) for i in B]}
        for key, pos in (("without", False), ("with", True)):
            a, b = layer0(A, pos)[-1], layer0(B, pos)[-1]
            data["order"][key] = {"a": r(a[:12].tolist(), 3), "b": r(b[:12].tolist(), 3), "change": r((a - b).norm() / a.norm())}
            print(f"  dog/man swapped, position={pos}: output of 'again' changes by {data['order'][key]['change']}")
    save("embeddings", data)

def mlp():
    """Lecture 7: MLP and residual stream"""
    ids = tok(SENTENCE, return_tensors="pt").input_ids
    seen = {"attn": [], "mlp": [], "in": [], "pre": [], "post": [], "raw": []}
    hooks = [m for h in g.h for m in (
        h.attn.register_forward_hook(lambda _, a, o: seen["attn"].append(o[0][0, -1].detach())),
        h.mlp.register_forward_hook(lambda _, a, o: seen["mlp"].append(o[0, -1].detach())),
        h.mlp.c_fc.register_forward_hook(lambda _, a, o: (seen["in"].append(a[0][0, -1].detach()), seen["pre"].append(o[0].detach()), None)[-1]),
        h.register_forward_hook(lambda _, a, o: seen["post"].append((o[0] if isinstance(o, tuple) else o)[0, -1].detach())),
        h.ln_2.register_forward_hook(lambda _, a, o: seen["raw"].append(a[0][0, -1].detach())),
    )]
    with torch.no_grad():
        out = model(ids)
        x0 = wte[ids[0, -1]] + wpe[ids.shape[1] - 1]
        for h in hooks: h.remove()
        total = x0 + sum(seen["attn"]) + sum(seen["mlp"])
        err = (total - seen["post"][-1]).norm() / total.norm()
        lens = []
        for x in [x0, *seen["post"]]:
            p = (g.ln_f(x) @ wte.T).softmax(-1)
            lens.append({"top": tok.decode([int(p.argmax())]), "p": r(p.max()), "tower": r(p[one(" tower")[0]], 5)})
        assert abs(lens[-1]["tower"] - float(out.logits[0, -1].softmax(-1)[one(" tower")[0]])) < 1e-3
    pre = seen["pre"][5][-1]
    count = lambda m: sum(p.numel() for p in m.parameters())
    params = {"tokens": wte.numel(), "positions": wpe.numel(), "attention": sum(count(h.attn) for h in g.h), "mlp": sum(count(h.mlp) for h in g.h), "norms": sum(count(h.ln_1) + count(h.ln_2) for h in g.h) + count(g.ln_f)}
    assert sum(params.values()) == count(model)
    data = {
        "lens": lens, "input": r(seen["in"][5].tolist(), 2), "pre": r(pre.tolist(), 2), "output": r(seen["mlp"][5].tolist(), 2), "params": params,
        "attnNorm": r([v.norm().item() for v in seen["attn"]], 1), "mlpNorm": r([v.norm().item() for v in seen["mlp"]], 1),
        "streamNorm": r([x0.norm().item(), *[v.norm().item() for v in seen["post"]]], 1), "sumError": float(err), "beforeNorm": r(seen["raw"][5].tolist(), 2), "active": r((torch.stack(seen["pre"]) > 0).float().mean()),
    }
    save("mlp", data)
    print("  residual sum error", float(err), "| layer 5 neurons above 0:", round((pre > 0).float().mean().item(), 3), "| all layers, all tokens:", round((torch.stack(seen["pre"]) > 0).float().mean().item(), 3))
    print("  lens:", [(l["top"], l["p"], l["tower"]) for l in lens], "\n  params", params, sum(params.values()))

def sampling():
    """Lecture 8: sampling"""
    prompt = "The robot opened the door and saw"
    ids = tok(prompt, return_tensors="pt").input_ids
    with torch.no_grad():
        logits = model(ids).logits[0, -1]
        p, i = logits.softmax(-1).sort(descending=True)
        cum = p.cumsum(0)
        ranks = sorted({int(round(10 ** (k * math.log10(len(p)) / 119))) for k in range(120)})
        greedy = model.generate(ids, max_new_tokens=40, do_sample=False, pad_token_id=50256)[0, ids.shape[1]:]
        texts = []
        for seed in range(6):
            torch.manual_seed(seed)
            s = model.generate(ids, max_new_tokens=40, do_sample=True, top_p=0.9, top_k=0, temperature=1.0, pad_token_id=50256)[0, ids.shape[1]:]
            texts.append(tok.decode(s))
        # A text where the model is sure, for comparison: the repeated sentence of the heads lecture.
        sure, at = model(tok(SENTENCE, return_tensors="pt").input_ids).logits[0, -1].softmax(-1).sort(descending=True)
    data = {
        "prompt": prompt, "vocab": len(p), "top": [{"token": tok.decode([int(a)]), "logit": r(logits[a], 3), "p": r(b, 5)} for a, b in zip(i[:40], p[:40])],
        "curve": [{"rank": k, "p": float(f"{float(p[k - 1]):.3g}")} for k in ranks], "nucleus": {str(q): int((cum < q).sum()) + 1 for q in (0.5, 0.9, 0.95, 0.99)},
        "names": [tok.decode([int(a)]) for a in i[:1500]], "greedy": tok.decode(greedy), "sampled": texts,
        "sure": {"prompt": SENTENCE, "names": [tok.decode([int(a)]) for a in at[:12]], "p": [r(b, 5) for b in sure[:12]]},
    }
    save("sampling", data)
    # All scores, best first, as thousandths below the best one: two bytes each.
    below = ((logits.max() - logits[i]) * 1000).round().to(torch.int32)
    assert below.max() < 65536 and below.min() == 0
    (OUT / "sampling-scores.bin").write_bytes(below.numpy().astype("<u2").tobytes())
    print("  top:", [(t["token"], t["p"]) for t in data["top"][:12]], "\n  nucleus", data["nucleus"], "\n  greedy:", repr(data["greedy"]), *[f"\n  seed {k}: {t!r}" for k, t in enumerate(texts)])

def cache():
    """Lecture 9: is the cache exact?"""
    ids = tok(SENTENCE, return_tensors="pt").input_ids
    with torch.no_grad():
        full = model(ids).logits[0, -1]
        past = model(ids[:, :-1], use_cache=True).past_key_values
        cached = model(ids[:, -1:], past_key_values=past, use_cache=True).logits[0, -1]
    print("\n== KV cache: largest logit difference with and without it:", float((full - cached).abs().max()))

def overview():
    """The whole model on one short sentence: lecture 0, and the opening of each lecture about a part of the model"""
    ids = tok("The small robot climbed the old", return_tensors="pt").input_ids
    layer, head = 0, OVERVIEW_HEAD
    acts, qkv = [], []
    hooks = [g.h[layer].mlp.act.register_forward_hook(lambda _, a, o: acts.append(o[0].detach())),
             g.h[layer].attn.c_attn.register_forward_hook(lambda _, a, o: qkv.append(o[0].detach()))]
    with torch.no_grad():
        out = model(ids, output_attentions=True)
    for h in hooks: h.remove()
    # The scores before softmax, for the last token in the head that is shown.
    q, k, _ = (m.view(ids.shape[1], 12, 64).transpose(0, 1) for m in qkv[0].split(768, dim=1))
    scores = (q[head, -1] @ k[head].T) / 8
    assert torch.allclose(scores.softmax(-1), out.attentions[layer][0, head, -1], atol=1e-5)
    p, i = out.logits[0, -1].softmax(-1).topk(6)
    data = {
        "tokens": [tok.decode([int(t)]) for t in ids[0]], "ids": ids[0].tolist(), "layer": layer, "head": head,
        "wte": r(wte[ids[0], :16].tolist(), 3), "wpe": r(wpe[:ids.shape[1], :16].tolist(), 3),
        "scores": r(scores.tolist(), 3),
        "attention": [r(a[0].tolist(), 3) for a in out.attentions], "neurons": r(acts[0][:, :40].tolist(), 2),
        "next": [{"token": tok.decode([int(a)]), "p": r(b)} for a, b in zip(i, p)],
    }
    # Lecture 0: "bank" starts as one vector and ends up as two. Cosine similarity after blocks 0, 1 and 4.
    with torch.no_grad():
        a, b = (model(tok(s, return_tensors="pt").input_ids, output_hidden_states=True).hidden_states for s in ("He sat on the river bank", "He put money in the bank"))
        start = torch.cosine_similarity(wte[one(" bank")[0]], wte[one(" bank")[0]], dim=0)
    data["bank"] = r([start, *(torch.cosine_similarity(a[n][0, -1], b[n][0, -1], dim=0) for n in (1, 4))], 3)
    save("overview", data)
    print("  next:", [(t["token"], t["p"]) for t in data["next"]])
    print("  scores:", data["scores"], "| neurons above 0:", round((acts[0] > 0).float().mean().item(), 3), "largest", round(acts[0].max().item(), 2), "| of the first 40:", round((acts[0][:, :40] > 0).float().mean().item(), 3))
    for n, h in enumerate(data["attention"][layer]): print("  head", n, "|", " | ".join(" ".join(f"{v:.2f}" for v in row[:t + 1]) for t, row in enumerate(h)))

OVERVIEW_HEAD = 7  # "old" gives 41% to "the" and spreads the rest: a clear picture that is not all or nothing

ALL = [tokens, embeddings, mlp, sampling, cache, overview]
for part in ALL:
    if len(sys.argv) < 2 or part.__name__ in sys.argv[1:]:
        part()
