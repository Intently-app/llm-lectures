# LLM lectures

3D animated scenes that explain how large language models work, for recording video lectures and later for the web.
Built with three.js. Everything on screen is computed, not drawn by hand: a small worked example runs live in the
browser, and the numbers about GPT-2 are exported from the real model.

| # | Lecture | Steps |
|---|---|---|
| 0 | **Inside a language model**: one flight through a whole GPT-2, and the plan for the series | 23 |
| 1 | **Before the transformer**: counting n-grams, convolution windows, recurrent networks, LSTM, the translation bottleneck, attention | 45 |
| 2 | **From text to tokens**: bytes, merges, how merges are learned, the vocabulary, what tokens cost | 24 |
| 3 | **Embeddings and position**: the token table, neighbours, why order needs help, GPT-2's learned positions, RoPE | 23 |
| 4 | **Attention, from the inside**: Q, K, V, one dot product, all scores, √dₖ, causal mask, softmax, weighted mix | 38 |
| 5 | **Inside softmax**: why exponentials, normalising, shift invariance, temperature, masking, vanishing gradient | 24 |
| 6 | **Many heads, in the real GPT-2**: 768 → 12 × 64, all 144 heads, previous-token and induction heads | 23 |
| 7 | **The MLP and the residual stream**: 24 additions to one vector, 768 → 3,072 → 768, GELU, the logit lens, parameters | 31 |
| 8 | **Choosing the next word**: the long tail, greedy loops, temperature, top-k, top-p, the random draw | 26 |
| 9 | **Why generation is fast: the KV cache**: repeated work, why keys and values can be kept, memory, shared heads | 27 |
| 10 | **Cheaper attention**: grouped-query attention, multi-head latent attention (MLA), DeepSeek sparse attention (DSA) | 20 |
| 11 | **Encoder and decoder**: attention with no mask, cross-attention, a real translation model, BERT, the three families | 20 |
| 12 | **Mixture of experts**: the router, top-k, total and active parameters, a real 32-expert model | 19 |

The order is the way a token travels through the model. Ideas and open work are in the
[issues](https://github.com/Intently-app/llm-lectures/issues).

## Roadmap

The lectures above are series 1. [ROADMAP.md](ROADMAP.md) lists what comes next, up to running, adapting and building a
model of your own, with the status of each lecture. [roadmap/PROCESS.md](roadmap/PROCESS.md) says how new ideas get on it.

## Present

```bash
npm install
npm run dev        # open the address it prints
```

| Key | Does |
|---|---|
| → or space | Next step. While a step is still moving: jump to its end |
| ← | Previous step |
| R | Replay this step |
| H | Hide the panel, so only the scene is recorded |
| T | Hide titles and formulas |
| F | Full screen |
| Drag, shift-drag, scroll | Orbit, pan, zoom. The next step takes the camera back |
| C | Reset the camera now |

The panel shows your speaker notes and sliders (temperature, mask, single scores). Neither is ever in an export.
The address keeps your place: `?lesson=softmax&step=8`.

## Export video

Use **Export…** in the app, or the command line:

```bash
npm run render -- softmax              # every step as its own 4K, 60 fps clip, in out/
npm run render -- softmax --step 3,5   # some steps
npm run render -- softmax --whole      # one file
npm run render -- softmax --no-text    # without titles and formulas
npm run render -- softmax --stills     # a PNG of each step, for a quick check
```

One clip per step is the easiest to edit: each ends on a still picture, so freeze the last frame for as long as you
talk. Frames are drawn one at a time for their exact timestamp, so a busy computer makes an export slower, never
jerky.

## Add a lecture

1. Copy a folder in `src/lessons/`, and add it to `src/lessons/index.ts`.
2. Put its formulas in its own `formulas.ts`, and list that file in `src/lessons/formulas.ts`. `\cq{Q}` colours a symbol like the query blocks.
3. Name the numbers that change (`channels`), then write `steps`: each moves some channels, and may move the camera
   (`shot`) and show a formula.
4. In `create`, build objects once and return a function that draws them for given channel values.
5. `npm test`, then `npm run render -- <id> --stills --mid` and look at the pictures.

### What to say

`scripts/` has one file per lecture: what to say in each step, and when the step starts and ends. It is written from the
`notes` in the code, so change the notes there and run `npm run script`; a test fails if the two differ.

In an exported video, each step lasts at least as long as its notes take to say at 140 words a minute, so you only need
to lay your voice over it. A lecture is as long as its topic needs.

### Reading the script on a phone

<https://intently-app.github.io/llm-lectures/> is a small teleprompter (`public/prompter.html`). Pick a lecture and tap
to start; at 100% each step scrolls past in the same time as in the video. It reads the scripts from `main`. The page
is served from the `gh-pages` branch: after changing it, copy it there as `index.html`.

### Parts of the model

Each part has one shape, the same in every lecture, so viewers know it before you name it. `npm run dev` and
`?lesson=parts` shows them side by side, in colour and in grey.

| Part | Shape | Use it with |
|---|---|---|
| Attention | staircase of beads on wires, twelve cards deep | `AttentionNet` |
| Softmax | funnel | `SoftmaxView`, or the `funnel` solid |
| MLP | a small network: few dots, many, few, joined by lines; one per token | `MlpView`, or `net` |
| Attention with no mask | a full square grid | `lattice` |
| Cross-attention | two sides braced across | `bridge` |
| Router | one line in, fanning out to dots | `fork` |
| Add | ring with a plus | `plusRing` |
| Norm | washer on the line | `washer` |
| KV cache | rack of blue and pink drawers | `drawer` |
| The whole model | all of the above | `Machine` |

They are in `src/parts/`. `Icons` draws many small ones at once. The solids in `shapes.ts` fill a 1 × 1 × 1 box: pass one
to `Cells` as `shape` and give each copy its real size.

A new lecture starts on the map if you wrap it with `startOnMap` in `src/lessons/index.ts`: the model appears with that
lecture's part lit, then folds into your first scene. A lecture that goes back to an old part shows that part's name and
number from the map, for example "7 MLP".

A part that is new needs four things: its shape in `shapes.ts`, its name in `PartId` and `PARTS`, code in `Machine` that
draws it and lights it (both in `Machine.ts`), and the place the lecture opens from in `SPOT` (`startOnMap.ts`).

### Other objects

`Mat` (a matrix of value blocks), `Matmul` with `Box` (matrix multiplication as a 3D box) and `Cells` (many blocks or
bars) already cover most of a transformer.

The GPT-2 data comes from `tools/export_gpt2.py` (attention patterns) and `tools/export_series.py` (everything else).
Run one with `uv run tools/export_series.py`; it also prints the facts quoted in the notes. Lecture 11's translation
numbers come from `tools/export_marian.py`, lecture 12's from `tools/export_granite_moe.py`.

Lecture 1's numbers come from tiny models trained by `uv run tools/train_history.py` (about ten minutes); the exact accuracies can differ a little on another machine.

## Publish

`npm run build` writes a static site to `dist/`. Each lecture loads only when opened.

## Licence

The code is under the [Apache License 2.0](LICENSE).

The lecture narration (the files in `scripts/` and the `notes` text in `src/lessons/`) and videos made from the
lectures are not covered by it: all rights reserved.

The models and data used by `tools/` have their own licences.

