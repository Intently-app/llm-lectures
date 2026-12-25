# /// script
# requires-python = ">=3.10,<3.14"
# dependencies = ["torch", "transformers", "numpy", "sentencepiece"]
# ///
"""Export a real translation model's numbers for lecture 11 (encoder and decoder).

    uv run tools/export_marian.py

The model is Helsinki-NLP/opus-mt-en-fr (Apache-2.0, about 300 MB), an encoder-decoder close to the 2017 design.
Writes public/data/translate.json and prints the facts quoted in the notes.
"""
import json, pathlib
import torch
from transformers import MarianMTModel, MarianTokenizer

# The revision is the safetensors copy Hugging Face's converter made (pull request 9 of the model's page): plain data.
# The main branch only has the old pickle format, which would have to be allowed to run code to load.
NAME, REVISION = "Helsinki-NLP/opus-mt-en-fr", "c96fcd7f38a4c0d1ac9b61e255b47f3f7ff55e5e"
TEXT = "The small robot found a red book."
OUT = pathlib.Path(__file__).resolve().parent.parent / "public" / "data" / "translate.json"

torch.set_num_threads(2)
tok = MarianTokenizer.from_pretrained(NAME, revision=REVISION)
model = MarianMTModel.from_pretrained(NAME, revision=REVISION, attn_implementation="eager", use_safetensors=True).eval()
cfg = model.config
word = lambda i: tok.convert_ids_to_tokens(i).replace("▁", " ").strip()

enc = tok(TEXT, return_tensors="pt")
ids = [cfg.decoder_start_token_id]
steps = []
with torch.no_grad():
    # One token at a time, always the most likely one, as the lecture shows it.
    while len(ids) < 20:
        out = model(**enc, decoder_input_ids=torch.tensor([ids]), output_attentions=True)
        p = out.logits[0, -1].softmax(-1)
        p[cfg.pad_token_id] = 0  # the model never writes the padding token
        p = p / p.sum()
        v, i = p.topk(4)
        steps.append([{"token": word(int(a)), "p": round(float(b), 4)} for a, b in zip(i, v)])
        ids.append(int(i[0]))
        if ids[-1] == cfg.eos_token_id:
            break
    out = model(**enc, decoder_input_ids=torch.tensor([ids[:-1]]), output_attentions=True)

rows = lambda a: [[round(float(x), 4) for x in r] for r in a]
source = [word(i) for i in enc.input_ids[0].tolist()]
data = {
    "model": NAME, "text": TEXT, "source": source, "input": [word(i) for i in ids[:-1]], "output": [word(i) for i in ids[1:]],
    "layers": cfg.encoder_layers, "heads": cfg.encoder_attention_heads, "width": cfg.d_model, "hidden": cfg.encoder_ffn_dim,
    "params": sum(p.numel() for p in model.parameters()),
    # [layer][head][row][column]
    "cross": [[rows(h) for h in a[0]] for a in out.cross_attentions],
    "encoder": [[rows(h) for h in a[0]] for a in out.encoder_attentions],
    "steps": steps,
}
OUT.write_text(json.dumps(data, separators=(",", ":")))
print(source, data["output"], data["params"], cfg.activation_function, sep="\n")
for l, a in enumerate(out.cross_attentions):
    m = a[0].mean(0)
    print(f"layer {l + 1} cross, mean of heads:", [(data["output"][i], source[int(r.argmax())], round(float(r.max()), 2)) for i, r in enumerate(m)])
e = torch.stack(out.encoder_attentions)[:, 0]
w = e.mean((0, 1))[:len(source) - 2, :len(source) - 2]  # the words only: no full stop, no end mark
print("encoder attention between words that goes to later ones:", round(float((w.triu(1).sum(1) / w.sum(1)).mean()), 2))
for s in steps: print([(t["token"], t["p"]) for t in s[:3]])
