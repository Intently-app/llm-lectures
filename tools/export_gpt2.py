# /// script
# requires-python = ">=3.10,<3.14"
# dependencies = ["torch", "transformers", "numpy"]
# ///
"""Export real GPT-2 (small) attention patterns for the lectures.

    uv run tools/export_gpt2.py

Writes public/data/gpt2-<id>.json: tokens, all 144 heads (12 layers x 12 heads), and the
model's top next-token predictions. Add a prompt to PROMPTS to get a new data file.
"""
import json, pathlib
import torch
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

PROMPTS = {
    "names": "When Mary and John went to the store, John gave a drink to",
    "repeat": "The small robot climbed the old tower. The small robot climbed the old",
}
OUT = pathlib.Path(__file__).resolve().parent.parent / "public" / "data"

tok = GPT2TokenizerFast.from_pretrained("gpt2")
model = GPT2LMHeadModel.from_pretrained("gpt2", attn_implementation="eager").eval()

for pid, text in PROMPTS.items():
    ids = tok(text, return_tensors="pt").input_ids
    with torch.no_grad():
        out = model(ids, output_attentions=True)
    att = torch.stack(out.attentions)[:, 0]  # layers, heads, T, T
    T = att.shape[-1]
    assert torch.allclose(att.sum(-1), torch.ones(1), atol=1e-4), "rows must sum to 1"
    assert att.triu(1).abs().max() == 0, "pattern must be causal"
    tokens = [tok.decode([i]) for i in ids[0].tolist()]
    logits = out.logits[0, -1]
    p, i = logits.softmax(-1).topk(10)
    top = [{"token": tok.decode([int(a)]), "p": round(float(b), 5), "logit": round(float(logits[a]), 4)} for a, b in zip(i, p)]
    data = {
        "model": "gpt2", "prompt": text, "tokens": tokens,
        "layers": att.shape[0], "heads": att.shape[1],
        "attention": [[[[round(v, 4) for v in row] for row in head] for head in layer] for layer in att.tolist()],
        "next": top,
    }
    path = OUT / f"gpt2-{pid}.json"
    path.write_text(json.dumps(data, separators=(",", ":")))
    print(f"\n{path.name}: {T} tokens, {path.stat().st_size // 1024} KB\n  {tokens}\n  next: {[(t['token'], t['p']) for t in top[:5]]}")

    def rank(name, score):
        v, idx = score.flatten().topk(5)
        print(f"  {name}: " + ", ".join(f"L{int(k) // 12}H{int(k) % 12}={float(x):.2f}" for x, k in zip(v, idx)))
    if pid == "names":
        # What happens to p("Mary") when one head is switched off? (Quoted in lecture 6.)
        mary = i[0]
        data["without"] = {}
        for l, h in [(10, 7), (11, 10), (9, 6), (9, 9)]:
            def cut_head(_, args, h=h):
                x = args[0].clone()
                x[..., h * 64 : (h + 1) * 64] = 0
                return (x,)
            hook = model.transformer.h[l].attn.c_proj.register_forward_pre_hook(cut_head)
            with torch.no_grad():
                data["without"][f"L{l}H{h}"] = round(float(model(ids).logits[0, -1].softmax(-1)[mary]), 4)
            hook.remove()
        path.write_text(json.dumps(data, separators=(",", ":")))
        print(f"  p(Mary) with one head off: {data['without']}")
    rank("previous token", torch.stack([att[:, :, t, t - 1] for t in range(2, T)]).mean(0))
    rank("last -> token 1", att[:, :, -1, 1])
    if pid == "names":
        rank("last -> Mary", att[:, :, -1, tokens.index(" Mary")])
        rank("last -> John", att[:, :, -1, tokens.index(" John")])
    seen = {}
    pairs = []
    for t, name in enumerate(tokens):
        if name in seen and seen[name] + 1 < t:
            pairs.append((t, seen[name] + 1))
        seen[name] = t
    if pairs:
        induction = lambda a: torch.stack([a[:, :, x, y] for x, y in pairs]).mean(0)
        rank("induction", induction(att))
        # How much do they depend on the previous-token head? (Quoted in the speaker notes.)
        def off(_, args, head=11):
            x = args[0].clone()
            x[..., head * 64 : (head + 1) * 64] = 0
            return (x,)
        hook = model.transformer.h[4].attn.c_proj.register_forward_pre_hook(off)
        with torch.no_grad():
            cut = model(ids, output_attentions=True)
        hook.remove()
        a2, p2 = torch.stack(cut.attentions)[:, 0], cut.logits[0, -1].softmax(-1)[i[0]]
        if pid == "repeat":
            data["without"] = {"L4H11": {"induction": [round(float(induction(att)[5, 5]), 4), round(float(induction(a2)[5, 5]), 4)], "next": round(float(p2), 4)}}
            path.write_text(json.dumps(data, separators=(",", ":")))
        print(f"  with L4H11 off: L5H5 induction {induction(att)[5, 5]:.2f} -> {induction(a2)[5, 5]:.2f}, p({tok.decode([int(i[0])])!r}) {p[0]:.3f} -> {p2:.3f}")
