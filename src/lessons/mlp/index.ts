import * as THREE from 'three';
import type { Lesson } from '../../engine/lesson.ts';
import { fmt, Tag } from '../../engine/text.ts';
import { fonts, theme, tokenHues } from '../../engine/theme.ts';
import { clamp01, lerp, smooth, stagger } from '../../engine/timeline.ts';
import { gelu } from '../../math/linalg.ts';
import { Cells, IDENTITY, valueColor, valueLift } from '../../objects/Cells.ts';
import { AttentionNet } from '../../parts/AttentionNet.ts';
import { Icons, type IconKind } from '../../parts/Icons.ts';
import type { MachineData } from '../../parts/Machine.ts';
import { disc, net as network, staircase } from '../../parts/shapes.ts';
import { act as toyAct, out as toyOut, pre as toyPre, READ, WRITE, X as toyX } from '../../math/mlpToy.ts';
import { loadData } from '../data.ts';

/** Written by tools/export_series.py from the real model, for the last token of the sentence ("old"). */
interface MlpData {
  lens: Array<{ top: string; p: number; tower: number }>;
  input: number[]; pre: number[]; output: number[];
  params: Record<'tokens' | 'positions' | 'attention' | 'mlp' | 'norms', number>;
  attnNorm: number[]; mlpNorm: number[]; streamNorm: number[]; active: number; beforeNorm: number[];
}

// Each part of the lecture has its own place in the scene.
const GROW_X = 490, NORM_X = 570, TOP_X = 650, LANES_X = 85, MLP_X = 170, TOY_X = 730, GELU_X = 250, LENS_X = 330, PARAM_X = 410;
const LAYERS = 12, STEP = 2.4;
const LANES = ['The', 'small', 'robot', 'climbed', 'the', 'old'];
const CURVE = { sx: 3.1, sy: 2.6, from: -4.6, to: 3.1 };

export const mlpLesson: Lesson = {
  id: 'mlp',
  title: 'The MLP and the residual stream',
  summary: 'One vector that every block adds to, what the MLP does to it, and how the answer forms layer by layer.',
  channels: { toy: 0, toyIn: 0, toyOne: 0, toyAll: 0, toyGate: 0, toyWrite: 0, toySum: 0, reads: 0, writes: 0, grow: 0, ln: 0, lnOut: 0, lnZoom: 0, skip: 0, relu: 0, top: 0, towerView: 0, per: 0, beam: 0, blocks: 0, flow: 0, sizes: 0, lanes: 0, mix: 0, think: 0, inp: 0, wide: 0, act: 0, out: 0, curve: 0, hist: 0, probe: -4.4, ball: 0, lens: 0, params: 0 },
  firstShot: { x: -2, y: 0, z: 0, r: 46, az: -16, el: 10 },
  steps: [
    {
      id: 'stream', title: 'One vector runs through the whole model', formula: 'mlp.block', drift: 5,
      notes: 'We have seen attention from the inside. Now we step back and follow one token through the whole model. Its vector travels along this line, through 12 blocks. Each block has two parts: attention, the staircase above, and the MLP, the small network below.',
      shot: { x: -1.8, y: 0, z: 0, r: 50, az: -16, el: 10 }, shotDur: 2,
      moves: [{ ch: 'beam', to: 1, at: 0.2, dur: 1.4 }, { ch: 'blocks', to: 1, at: 1.2, dur: 6, ease: 'linear' }, { ch: 'flow', to: 1, at: 8, dur: 9, ease: 'linear' }],
    },
    {
      id: 'ring', title: 'Nothing is replaced, only added', formula: 'mlp.block', drift: -5,
      notes: 'Look at the rings. Each part takes a copy of the vector, computes something from it, and adds the result back. It never overwrites. This running line is called the residual stream. Think of it as a shared notebook: every layer may read all of it, and may only write by adding to what is already there.',
      shot: { x: -10, y: 0, z: 0, r: 30, az: -20, el: 14 }, shotDur: 24,
      moves: [{ ch: 'flow', to: 0, at: 0, dur: 0.1 }, { ch: 'flow', to: 0.3, at: 3, dur: 18, ease: 'linear' }],
    },
    {
      id: 'sum', title: 'So the result is a plain sum', formula: 'mlp.sum', drift: 5,
      notes: 'Because the parts only add, the vector at the end is a simple sum: the starting embedding, plus twelve results from attention, plus twelve from the MLPs. We checked this on GPT-2, and the sum agrees with the model to about seven digits. It also gives the training signal a direct path back to the first layers.',
      shot: { x: -1.8, y: 0, z: 0, r: 50, az: -16, el: 10 }, shotDur: 2.4,
      moves: [{ ch: 'flow', to: 0, at: 0, dur: 0.5 }, { ch: 'flow', to: 1, at: 4, dur: 16, ease: 'linear' }],
    },
    {
      id: 'sizes', title: 'Who writes the most?', formula: 'mlp.sum', drift: -5,
      notes: 'These bars show the real length of each contribution for our token. They are far from equal. Early and middle layers write small amounts, and the last layers write by far the most: the final attention block alone is several times larger than any before it. A long vector is not always more important, but it moves the sum further.',
      shot: { x: -1.8, y: 0, z: 0, r: 50, az: -16, el: 10 }, shotDur: 2,
      moves: [{ ch: 'flow', to: 1, at: 0, dur: 0.1 }, { ch: 'sizes', to: 1, at: 3, dur: 8, ease: 'linear' }],
    },
    {
      id: 'grow', title: 'The stream keeps growing', formula: 'mlp.sum', drift: 5,
      notes: 'Each part adds to the vector, and in practice it gets longer. It starts at length 4.8, as the embedding plus the position. After the first block it is 54, after six blocks 90, and at the end 499. So late blocks are handed a much larger vector than early ones. That has to be dealt with.',
      shot: { x: GROW_X, y: 2.6, z: 0, r: 33, az: -10, el: 9 }, shotDur: 3,
      moves: [{ ch: 'beam', to: 0, at: 0, dur: 0.6 }, { ch: 'blocks', to: 0, at: 0, dur: 0.6 }, { ch: 'flow', to: 0, at: 0, dur: 0.6 }, { ch: 'sizes', to: 0, at: 0, dur: 0.6 }, { ch: 'grow', to: 1, at: 2.5, dur: 14, ease: 'linear' }],
    },
    {
      id: 'mix', title: 'Attention mixes tokens', formula: 'mlp.block', drift: -5,
      notes: 'Now several tokens at once, one line each. In attention, information moves between the lines. Follow one colour down the staircase: it always travels from an earlier token to a later one. A bigger bead means a larger weight, and these are real weights from one head. This is the only place in a block where tokens talk.',
      shot: { x: LANES_X - 1.6, y: 0.4, z: 0, r: 38, az: -18, el: 11 }, shotDur: 2.8,
      moves: [{ ch: 'grow', to: 0, at: 0, dur: 0.6 }, { ch: 'lanes', to: 1, at: 2, dur: 1.4 }, { ch: 'mix', to: 1, at: 5, dur: 14, ease: 'linear' }],
    },
    {
      id: 'think', title: 'The MLP does not mix', formula: 'mlp.block', drift: 5,
      notes: 'The MLP is different. Every token goes through it alone. The same function, with the same weights, runs on each line, and no line can see another. So a block has a simple rhythm: attention collects information from other tokens, and then the MLP works on what has been collected, one token at a time.',
      shot: { x: LANES_X - 1.6, y: 0.4, z: 0, r: 39, az: -5, el: 11 }, shotDur: 24,
      moves: [{ ch: 'think', to: 1, at: 4, dur: 14, ease: 'linear' }],
    },
    {
      id: 'norm', title: 'First, LayerNorm brings the size back', formula: 'mlp.norm', drift: -5,
      notes: 'Before a part reads the stream, the vector is normalised. Above are the 768 real numbers going into the MLP of the sixth block of GPT-2: they reach past 40. Below is what the MLP actually receives, drawn at the same scale: you can hardly see it. The numbers are shifted to mean zero, scaled to spread one, then given a learned scale and shift.',
      shot: { x: NORM_X - 2, y: 0.4, z: 0, r: 44, az: 0, el: 4 }, shotDur: 3,
      moves: [{ ch: 'lanes', to: 0, at: 0, dur: 0.6 }, { ch: 'mix', to: 0, at: 0, dur: 0.6 }, { ch: 'think', to: 0, at: 0, dur: 0.6 }, { ch: 'ln', to: 1, at: 2, dur: 5, ease: 'linear' }, { ch: 'lnOut', to: 1, at: 9, dur: 4, ease: 'linear' }],
    },
    {
      id: 'normzoom', title: 'Same shape, tamer size', formula: 'mlp.norm', drift: 5,
      notes: 'Magnify the lower row ten times and nearly the same pattern is there. The spread went from 3.17 to 0.23. So however large the stream has become, every part sees input of a familiar size, and training stays stable. Note that LayerNorm works on a copy: the stream itself is not touched.',
      shot: { x: NORM_X - 2, y: 0.2, z: 0, r: 43, az: -4, el: 5 }, shotDur: 20,
      moves: [{ ch: 'lnZoom', to: 1, at: 2, dur: 4 }],
    },
    {
      id: 'toynet', title: 'A tiny MLP first', formula: 'mlp.full', drift: -4,
      notes: 'Before the real one, here is an MLP small enough to do by hand. Three numbers come in on the left. In the middle are six neurons. Three numbers go out on the right. Every line is one learned weight. The numbers in this small one are ones we chose.',
      shot: { x: TOY_X - 1.2, y: 0, z: 0, r: 37, az: -8, el: 6 }, shotDur: 2.8,
      moves: [{ ch: 'ln', to: 0, at: 0, dur: 0.6 }, { ch: 'lnOut', to: 0, at: 0, dur: 0.6 }, { ch: 'lnZoom', to: 0, at: 0, dur: 0.6 }, { ch: 'toy', to: 1, at: 1.5, dur: 6, ease: 'linear' }, { ch: 'toyIn', to: 1, at: 8, dur: 2 }],
    },
    {
      id: 'toyread', title: 'One neuron reads', formula: 'mlp.read', drift: 4,
      notes: 'Take the top neuron. It has one weight for each input: 1, 0 and one half. It multiplies each input by its weight and adds them up. 1 times 1 is 1. Minus 1 times 0 is nothing. 2 times one half is 1. Together that is 2; this small one has its biases at zero. It is a dot product, the same as in attention: how well does the input match what this neuron looks for?',
      shot: { x: TOY_X - 1.2, y: 0, z: 0, r: 37, az: -5, el: 6 }, shotDur: 2,
      moves: [{ ch: 'toyOne', to: 1, at: 1, dur: 18, ease: 'linear' }],
    },
    {
      id: 'toyall', title: 'Every neuron reads at once', formula: 'mlp.read', drift: -4,
      notes: 'All six neurons do the same, each with its own three weights, so each gets its own number. Two of them come out positive. Four come out negative: the input does not match what they look for. All these rows of weights together form the first matrix.',
      shot: { x: TOY_X - 1.2, y: 0, z: 0, r: 37, az: -8, el: 6 }, shotDur: 2,
      moves: [{ ch: 'toyAll', to: 1, at: 2, dur: 10, ease: 'linear' }],
    },
    {
      id: 'toygate', title: 'The gate: on or off', formula: 'mlp.gate', drift: 4,
      notes: 'Then each number passes through a gate called GELU, which we look at closely in a moment. Positive numbers pass almost unchanged: 2 becomes 1.95. Negative numbers are squashed to nearly zero. So two neurons are now on, and four are off.',
      shot: { x: TOY_X - 1.2, y: 0, z: 0, r: 37, az: -5, el: 6 }, shotDur: 2,
      moves: [{ ch: 'toyGate', to: 1, at: 3, dur: 7, ease: 'linear' }],
    },
    {
      id: 'toywrite', title: 'A neuron that is on writes', formula: 'mlp.write', drift: -4,
      notes: 'Each neuron has a second set of weights, this time one for each output. It is what the neuron wants to say. The top neuron writes one half, 1 and 0, multiplied by how active it is, 1.95. So it sends about 0.98, 1.95 and nothing to the three outputs.',
      shot: { x: TOY_X - 1.2, y: 0, z: 0, r: 37, az: -8, el: 6 }, shotDur: 2,
      moves: [{ ch: 'toyWrite', to: 1, at: 3, dur: 10, ease: 'linear' }],
    },
    {
      id: 'toysum', title: 'Add up what they write', formula: 'mlp.write', drift: 4,
      notes: 'Do this for every neuron and add everything up. The two that are on give nearly all of the result; the four that are off add almost nothing. These three numbers are the output of the MLP, and they are added back into the stream. That is the whole machine: read, gate, write.',
      shot: { x: TOY_X - 1.2, y: 0, z: 0, r: 37, az: -5, el: 6 }, shotDur: 2,
      moves: [{ ch: 'toyWrite', to: 0, at: 0, dur: 0.8 }, { ch: 'toySum', to: 1, at: 2, dur: 9, ease: 'linear' }],
    },
    {
      id: 'expand', title: 'The real one: 768 numbers become 3,072', formula: 'mlp.full', drift: -5,
      notes: 'Now the same thing in GPT-2, for the token old. Each small square is one real number: 768 on the left instead of three, and 3,072 neurons instead of six. Each neuron does what we just did. It reads all 768 numbers through its own weights, and the lines show one neuron doing that. Bright means a good match.',
      shot: { x: MLP_X - 1, y: 0, z: 0, r: 47, az: -16, el: 8 }, shotDur: 2.8,
      moves: [{ ch: 'toy', to: 0, at: 0, dur: 0.6 }, { ch: 'toyOne', to: 0, at: 0, dur: 0.6 }, { ch: 'toyIn', to: 0, at: 0, dur: 0.6 }, { ch: 'toyAll', to: 0, at: 0, dur: 0.6 }, { ch: 'toyGate', to: 0, at: 0, dur: 0.6 }, { ch: 'toySum', to: 0, at: 0, dur: 0.6 }, { ch: 'inp', to: 1, at: 2, dur: 3, ease: 'linear' }, { ch: 'wide', to: 1, at: 6, dur: 8, ease: 'linear' }, { ch: 'reads', to: 1, at: 14, dur: 3 }],
    },
    {
      id: 'linear', title: 'Two matrices alone would be one', formula: 'mlp.linear', drift: 5,
      notes: 'Then a second matrix brings it back to 768. But two matrices in a row are only one matrix. If nothing happened in between, all 3,072 numbers in the middle would be pointless, because the two could be multiplied together in advance. Something that is not linear must stand between them.',
      shot: { x: MLP_X, y: 0, z: 0, r: 44, az: -6, el: 12 }, shotDur: 8,
      moves: [{ ch: 'reads', to: 0, at: 0, dur: 0.6 }, { ch: 'out', to: 1, at: 2, dur: 3, ease: 'linear' }, { ch: 'skip', to: 1, at: 9, dur: 3 }],
    },
    {
      id: 'gelu', title: 'GELU: a soft gate', formula: 'mlp.gelu', drift: -5,
      notes: 'That something is GELU. It acts on each of the 3,072 numbers on its own. A large positive number passes almost unchanged. A negative number is pushed to about zero. Watch the point slide along the curve: at minus 4 almost nothing comes out, at zero it starts to open, and by 2 the output nearly equals the input.',
      shot: { x: GELU_X - 1.6, y: 2.4, z: 0, r: 34, az: -10, el: 8 }, shotDur: 2.8,
      moves: [{ ch: 'inp', to: 0, at: 0, dur: 0.6 }, { ch: 'wide', to: 0, at: 0, dur: 0.6 }, { ch: 'act', to: 0, at: 0, dur: 0.6 }, { ch: 'out', to: 0, at: 0, dur: 0.6 }, { ch: 'skip', to: 0, at: 0, dur: 0.6 }, { ch: 'curve', to: 1, at: 2, dur: 3 }, { ch: 'ball', to: 1, at: 6, dur: 0.6 }, { ch: 'probe', to: 2.8, at: 9, dur: 12 }],
    },
    {
      id: 'relu', title: 'A smooth cousin of ReLU', formula: 'mlp.gelu', drift: 5,
      notes: 'You may know ReLU, which simply cuts off everything below zero, with a sharp corner. It is drawn here in grey. GELU is the smooth version: it dips slightly below zero, and it has a slope almost everywhere, so a neuron that is just below zero still receives a training signal. GPT-2 uses a close approximation of this curve.',
      shot: { x: GELU_X, y: 3.2, z: 0, r: 37, az: -4, el: 8 }, shotDur: 22,
      moves: [{ ch: 'ball', to: 0, at: 0, dur: 0.6 }, { ch: 'relu', to: 1, at: 3, dur: 3 }],
    },
    {
      id: 'hist', title: 'Most inputs are negative', formula: 'mlp.gelu', drift: -5,
      notes: 'Behind the curve are the real values going into it: all 3,072 of them, sorted into bins by size. The great mass lies below zero. More than five out of six are negative. So for this token and this layer, the gate is mostly shut, and only a small group of neurons gets through.',
      shot: { x: GELU_X - 1.6, y: 2.4, z: 0, r: 34, az: -10, el: 8 }, shotDur: 3,
      moves: [{ ch: 'relu', to: 0, at: 0, dur: 0.6 }, { ch: 'hist', to: 1, at: 3, dur: 8, ease: 'linear' }],
    },
    {
      id: 'sparse', title: 'Only a few neurons stay on', formula: 'mlp.full', drift: 5,
      notes: 'Back inside the MLP, now with the gate applied. Raised tiles are neurons above zero, about 14 percent of them here. Over every layer and every token of our sentence it is about 16 percent. Each token switches on its own set, so the same weights do different work for different words.',
      shot: { x: MLP_X + 1, y: 0, z: 0, r: 49, az: -22, el: 14 }, shotDur: 2.8,
      moves: [{ ch: 'curve', to: 0, at: 0, dur: 0.6 }, { ch: 'hist', to: 0, at: 0, dur: 0.6 }, { ch: 'ball', to: 0, at: 0, dur: 0.6 }, { ch: 'relu', to: 0, at: 0, dur: 0.6 }, { ch: 'inp', to: 1, at: 0.6, dur: 0.1 }, { ch: 'wide', to: 1, at: 0.6, dur: 0.1 }, { ch: 'act', to: 1, at: 4, dur: 8 }],
    },
    {
      id: 'top', title: 'Even fewer are strong', formula: 'mlp.full', drift: -5,
      notes: 'Line the neurons up from strongest to weakest and look at the first 128. The fall is very steep. Only 15 of the 3,072 are above 1, and 279 are above 0.1. The other 2,800 or so are each small, but there are so many of them that together they still count. So do not read a layer as only its strongest neurons.',
      shot: { x: TOP_X - 1.5, y: 2.4, z: 0, r: 36, az: -8, el: 9 }, shotDur: 3,
      moves: [{ ch: 'inp', to: 0, at: 0, dur: 0.6 }, { ch: 'wide', to: 0, at: 0, dur: 0.6 }, { ch: 'act', to: 0, at: 0, dur: 0.6 }, { ch: 'out', to: 0, at: 0, dur: 0.6 }, { ch: 'skip', to: 0, at: 0, dur: 0.6 }, { ch: 'top', to: 1, at: 2.5, dur: 12, ease: 'linear' }],
    },
    {
      id: 'write', title: 'Each neuron writes a vector', formula: 'mlp.full', drift: 5,
      notes: 'The second matrix holds one more vector for every neuron: what that neuron wants to add to the stream. Each one is multiplied by how active its neuron is, and they are all summed, with a bias; the lines show the most active neurons writing. That sum, 768 numbers, is the output of the MLP, and it is what gets added back at the ring.',
      shot: { x: MLP_X - 1, y: 0, z: 0, r: 47, az: -16, el: 8 }, shotDur: 2.8,
      moves: [{ ch: 'top', to: 0, at: 0, dur: 0.6 }, { ch: 'inp', to: 1, at: 0.6, dur: 0.1 }, { ch: 'wide', to: 1, at: 0.6, dur: 0.1 }, { ch: 'act', to: 1, at: 0.6, dur: 0.1 }, { ch: 'writes', to: 1, at: 5, dur: 3 }, { ch: 'out', to: 1, at: 6, dur: 10, ease: 'linear' }],
    },
    {
      id: 'memory', title: 'One way to read it: a memory', formula: 'mlp.full', drift: -5,
      notes: 'So the MLP has two halves. The first matrix looks for patterns, and the second says what to add when a pattern is found. That is why people describe the MLP as a memory of key and value pairs: if the input looks like this, write that. It is a useful picture, though single neurons rarely stand for one clean idea.',
      shot: { x: MLP_X, y: -1, z: 0, r: 52, az: -22, el: 18 }, shotDur: 24,
      moves: [],
    },
    {
      id: 'lens', title: 'Watch the answer form', formula: 'mlp.lens', drift: 5,
      notes: 'Now the question of what all this adds up to. The sentence is: the small robot climbed the old tower, the small robot climbed the old. After each block we read the stream as if it were the last one, and ask for the most likely next token. This trick is called the logit lens. Its early readings are rough.',
      shot: { x: LENS_X - 0.8, y: 1.7, z: 0, r: 47, az: -13, el: 9 }, shotDur: 2.8,
      moves: [{ ch: 'writes', to: 0, at: 0, dur: 0.6 }, { ch: 'inp', to: 0, at: 0, dur: 0.6 }, { ch: 'wide', to: 0, at: 0, dur: 0.6 }, { ch: 'act', to: 0, at: 0, dur: 0.6 }, { ch: 'out', to: 0, at: 0, dur: 0.6 }, { ch: 'skip', to: 0, at: 0, dur: 0.6 }, { ch: 'lens', to: 1, at: 3, dur: 16, ease: 'linear' }],
    },
    {
      id: 'early', title: 'First it repeats, then it finishes', formula: 'mlp.lens', drift: -5,
      notes: 'Read from the left. At first the model only repeats old, the token it is standing on. Then it tries to carry on the word: old fashioned, or oldest. These are reasonable guesses after the word old. The earlier sentence does not show in the top guess yet.',
      shot: { x: LENS_X - 2, y: 1.8, z: 0, r: 46, az: -8, el: 8 }, shotDur: 22,
      moves: [],
    },
    {
      id: 'tower', title: 'After eight blocks: tower', formula: 'mlp.lens', drift: 5,
      notes: 'Now the bars show one word only: the probability of tower, after each block. It is practically nothing for the first seven. After the eighth it jumps to 0.76, and it stays high to the end. Somewhere in the middle of the network the model looked back, found the earlier sentence, and copied from it. The last lecture on heads showed how.',
      shot: { x: LENS_X - 0.8, y: 1.7, z: 0, r: 47, az: -13, el: 9 }, shotDur: 2.8,
      moves: [{ ch: 'towerView', to: 1, at: 3, dur: 3 }],
    },
    {
      id: 'params', title: 'Where the parameters live', formula: 'mlp.params', drift: -5,
      notes: 'GPT-2 small has 124 million parameters. Almost half of them, 57 million, sit in the MLPs. The token table holds 39 million, attention 28 million, and the position table less than 1 percent. So when you hear that a model is large, much of what is large is this part.',
      shot: { x: PARAM_X - 1.8, y: 2.1, z: 0, r: 39, az: -14, el: 10 }, shotDur: 2.8,
      moves: [{ ch: 'lens', to: 0, at: 0, dur: 0.6 }, { ch: 'towerView', to: 0, at: 0, dur: 0.6 }, { ch: 'params', to: 1, at: 3, dur: 8, ease: 'linear' }],
    },
    {
      id: 'perblock', title: 'Twice as much as attention', formula: 'mlp.params', drift: 5,
      notes: 'Block by block the reason is simple. Attention has four matrices of size d by d, which is 2.4 million numbers. The MLP has two matrices, each four times wider, so 8 d squared, which is 4.7 million. In larger models the token table matters less, and the MLP share grows towards two thirds.',
      shot: { x: PARAM_X - 1.5, y: 2.8, z: 0, r: 41, az: -4, el: 9 }, shotDur: 20,
      moves: [{ ch: 'per', to: 1, at: 5, dur: 2 }],
    },
    {
      id: 'recap', title: 'Read, compute, add', formula: 'mlp.block', drift: -5,
      notes: 'To sum up. One vector per token runs through the model. Attention lets tokens exchange information, the MLP works on each token alone, and both add their result to the stream. LayerNorm keeps what they read at a steady size. Next: at the end of the stream, how the model picks a word.',
      shot: { x: -1.8, y: 0, z: 0, r: 50, az: -16, el: 10 }, shotDur: 3,
      moves: [{ ch: 'params', to: 0, at: 0, dur: 0.6 }, { ch: 'per', to: 0, at: 0, dur: 0.6 }, { ch: 'beam', to: 1, at: 2, dur: 1.5 }, { ch: 'blocks', to: 1, at: 3, dur: 3, ease: 'linear' }, { ch: 'flow', to: 1, at: 8, dur: 12, ease: 'linear' }],
    },
  ],
  controls: [{ ch: 'probe', label: 'Input to GELU', min: -4.4, max: 3, step: 0.05, from: 'gelu' }],

  async create({ root, camera }) {
    const [data, model] = await Promise.all([loadData<MlpData>('mlp'), loadData<MachineData>('overview')]);
    const hue = Object.fromEntries((['x', 'w', 's', 'z', 'mute', 'ink'] as const).map((h) => [h, new THREE.Color(theme[h])])) as Record<'x' | 'w' | 's' | 'z' | 'mute' | 'ink', THREE.Color>;
    const p = new THREE.Vector3(), q = new THREE.Vector3(), a = new THREE.Vector3(), b = new THREE.Vector3(), c = new THREE.Color();
    const quiet = (text: string, h: number) => new Tag(root, [{ text, color: theme.mute, weight: 500 }], h);

    // --- The stream --------------------------------------------------------------------------------------
    const beam = new Cells(root, 2), parts = new Cells(root, LAYERS * 2, { text: true }), wires = new Cells(root, LAYERS * 4, { plain: true });
    const START = -(LAYERS * STEP) / 2 - 0.6, END = -START + 0.2;
    const partNames = [new Tag(root, [{ text: 'attention', color: theme.s }], 0.95), new Tag(root, [{ text: 'MLP', color: theme.w }], 0.95)];
    const inName = new Tag(root, 'old', 0.95);
    // Each block: attention above the stream, the MLP below it, and a ring where each result is added. The last two stand beside the names.
    const icons = new Icons(root, [...Array.from({ length: LAYERS * 2 }, (_, k): IconKind => (k % 2 ? 'mlp' : 'attention')), ...Array<IconKind>(LAYERS * 2).fill('add'), 'attention', 'mlp']);
    const longest = Math.max(...data.attnNorm, ...data.mlpNorm);

    // --- Token lanes ---------------------------------------------------------------------------------------
    const L = LANES.length, lanes = new Cells(root, L, { plain: true }), net = new AttentionNet(root, 1, L);
    const pulses = new Cells(root, L), mlps = new Cells(root, L, { shape: network(3.4 / 1.2) }), card = new Cells(root, 1, { shape: staircase(L) });
    const laneHues = LANES.map((_, i) => new THREE.Color(tokenHues[i % tokenHues.length])), weights = model.attention[model.layer][model.head];
    const laneNames = LANES.map((t, i) => new Tag(root, [{ text: t, color: tokenHues[i % tokenHues.length] }], 0.8));
    const laneParts = [new Tag(root, [{ text: 'attention', color: theme.s }], 0.95), new Tag(root, [{ text: 'MLP', color: theme.w }], 0.95)];
    const laneY = (i: number) => (2.5 - i) * 1.55;

    // --- Inside one MLP --------------------------------------------------------------------------------------
    const small = { rows: 32, cols: 24 }, big = { rows: 48, cols: 64 }, S = 0.24;
    const IN_X = -12.6, OUT_X = 13;
    // 4,608 cells: the group is hidden as a whole, so they cost nothing while the camera is elsewhere.
    const grids = new THREE.Group();
    root.add(grids);
    const input = new Cells(grids, 768, { plain: true }), hidden = new Cells(grids, 3072, { plain: true }), output = new Cells(grids, 768, { plain: true });
    const frame = new Cells(root, 4, { plain: true });
    const readLines = new Cells(root, 24, { plain: true }), writeLines = new Cells(root, 24, { plain: true });
    const top = (v: number[]) => v.map(Math.abs).sort((x, y) => x - y)[Math.floor(v.length * 0.98)];
    const inMax = top(data.input), outMax = top(data.output), post = data.pre.map(gelu), preMax = 2;
    const sizes = [['768', 'x'], ['3,072', 'w'], ['768', 'z']].map(([t, h]) => new Tag(root, [{ text: t, color: theme[h as 'x' | 'w' | 'z'], font: fonts.mono }], 1));
    const active = post.filter((v) => v > 0).length / post.length;
    const byStrength = post.map((v, i) => [v, i]).sort((x, y) => y[0] - x[0]).map(([, i]) => i);
    const tile = (i: number) => [((i % big.cols) - (big.cols - 1) / 2) * S, ((big.rows - 1) / 2 - Math.floor(i / big.cols)) * S];
    const activeTag = new Tag(root, [{ text: `${fmt(active * 100, 0)}% above zero`, color: theme.w }], 0.95);

    // --- The tiny MLP, by hand -------------------------------------------------------------------------------------
    const inY = (i: number) => (1 - i) * 3.4, nY = (n: number) => (2.5 - n) * 1.85, IN = -9.5, OUT = 9.5;
    const nodes = new Cells(root, 3 + 6 + 3, { shape: disc(), text: true }), edges = new Cells(root, 36, { plain: true });
    const num = (text: string, color: string, h = 0.8) => new Tag(root, [{ text, color, font: fonts.mono }], h);
    const shown = (v: number) => (Math.abs(v) < 0.005 ? '0.00' : fmt(v));
    const weightTags = [0, 1, 2].map((i) => num(`×${READ[0][i]}`, theme.w)), writeTags = [0, 1, 2].map((j) => num(`×${WRITE[0][j]}`, theme.w));
    const readSum = num(`${toyX.map((v, i) => `${v}×${READ[0][i]}`.replace(/-(\d(\.\d)?)/g, '(−$1)')).join(' + ')} = ${toyPre[0]}`, theme.ink, 0.9);
    const sendTags = [0, 1, 2].map((j) => num(`+${shown(toyAct[0] * WRITE[0][j])}`, theme.z));
    const toyNames = [quiet('in: 3 numbers', 0.75), quiet('6 neurons', 0.75), quiet('out: 3 numbers', 0.75)];

    // --- GELU ------------------------------------------------------------------------------------------------------
    class Gelu extends THREE.Curve<THREE.Vector3> {
      override getPoint(t: number, o = new THREE.Vector3()) { const x = lerp(CURVE.from, CURVE.to, t); return o.set(GELU_X + 2 + x * CURVE.sx, gelu(x) * CURVE.sy, 0); }
    }
    const tube = new THREE.TubeGeometry(new Gelu(), 240, 0.09, 10);
    const curve = new THREE.Mesh(tube, new THREE.MeshBasicMaterial({ color: theme.ink }));
    root.add(curve);
    const BIN = 0.2, first = Math.floor(CURVE.from / BIN), bins = Array.from({ length: Math.ceil((CURVE.to - CURVE.from) / BIN) + 1 }, (_, i) => {
      const from = (first + i) * BIN;
      return { x: from + BIN / 2, n: data.pre.filter((v) => v >= from && v < from + BIN).length };
    });
    const fullest = Math.max(...bins.map((k) => k.n));
    const hist = new Cells(root, bins.length), axes = new Cells(root, 3, { plain: true }), ball = new Cells(root, 1);
    const reading = new Tag(root, ' ', 0.85), axisNames = [quiet('−4', 0.62), quiet('−2', 0.62), quiet('0', 0.62), quiet('2', 0.62)];

    // --- Logit lens --------------------------------------------------------------------------------------------------
    const G = data.lens.length, pct = (v: number) => `${fmt(v * 100, v < 0.005 ? 1 : 0)}%`, lens = new Cells(root, G, { text: true, shadow: true });
    const guesses = data.lens.map((l) => new Tag(root, [{ text: l.top.startsWith(' ') ? l.top.trim() : `-${l.top}`, color: l.top === ' tower' ? theme.z : theme.ink }], 0.72));
    const stops = data.lens.map((_, i) => quiet(i ? `${i}` : 'input', 0.62));
    const after = quiet('blocks passed', 0.62);

    // --- Parameters ----------------------------------------------------------------------------------------------------
    const shares = ([['mlp', 'MLP'], ['tokens', 'token table'], ['attention', 'attention'], ['positions', 'positions']] as const).map(([k, name]) => ({ n: data.params[k], tag: new Tag(root, name, 0.85) }));
    const total = Object.values(data.params).reduce((x, y) => x + y, 0);
    const bars = new Cells(root, shares.length, { text: true, shadow: true });
    const percents = shares.map((s) => quiet(`${fmt((s.n / total) * 100, s.n / total < 0.01 ? 1 : 0)}%`, 0.7));

    // --- The stream's length, LayerNorm and the strongest neurons -----------------------------------------
    const S_N = data.streamNorm.length, grown = new Cells(root, S_N, { text: true, shadow: true });
    const grownAt = data.streamNorm.map((_, i) => quiet(i ? `${i}` : 'input', 0.62));
    const grownName = quiet('length of the vector after each block', 0.75);
    const spread = (v: number[]) => { const mean = v.reduce((x, y) => x + y, 0) / v.length; return Math.sqrt(v.reduce((x, y) => x + (y - mean) ** 2, 0) / v.length); };
    const rows = [data.beforeNorm, data.input], rowCells = rows.map(() => new Cells(root, 768, { plain: true }));
    const UNIT = 4.2 / Math.max(...data.beforeNorm.map(Math.abs)); // one scale for both rows
    const rowTags = rows.map((v, i) => new Tag(root, [{ text: i ? 'what the MLP reads' : 'in the stream', color: theme.ink }, { text: `   spread ${fmt(spread(v))}`, color: theme.mute, size: 0.85 }], 0.85));
    const zoomTag = new Tag(root, [{ text: 'drawn ×10', color: theme.ink }], 0.85);
    const TOP = 128, strongest = [...post].sort((x, y) => y - x).slice(0, TOP), topBars = new Cells(root, TOP, { shadow: true });
    const above = [1, 0.1].map((t) => post.filter((v) => v > t).length);
    const topTags = [new Tag(root, `${above[0]} of 3,072 above 1`, 0.95), new Tag(root, [{ text: `${above[1]} above 0.1`, color: theme.mute }], 0.95), quiet('the 128 strongest neurons, in order', 0.75)];
    const oneMatrix = new Tag(root, [{ text: 'without a gate: one matrix, 768 → 768', color: theme.bad }], 1.2);
    const perBlock = (['attention', 'mlp'] as const).map((k) => new Tag(root, [{ text: `${fmt(data.params[k] / LAYERS / 1e6, 1)}M per block`, color: theme.ink }], 0.8));
    const reluLine = new Cells(root, 2, { plain: true }), reluName = quiet('ReLU', 0.75);

    /** One grid of values as thin tiles, or as bars when `tall` is given. */
    const grid = (cells: Cells, g: typeof small, x0: number, color: THREE.Color, show: number, value: (i: number) => number, max: number, tall?: (i: number) => number) => {
      const n = g.rows * g.cols;
      for (let i = 0; i < n; i++) {
        const col = i % g.cols, row = Math.floor(i / g.cols), s = stagger(show, col, g.cols, 0.6);
        if (s < 0.002) { cells.hide(i); continue; }
        const d = 0.12 + (tall?.(i) ?? 0);
        cells.put(i, p.set(MLP_X + x0 + (col - (g.cols - 1) / 2) * S, ((g.rows - 1) / 2 - row) * S, d / 2), IDENTITY, S * 0.88 * s, S * 0.88 * s, d, valueColor(color, value(i), max, c));
      }
      cells.commit();
    };

    return (ch) => {
      const looking = (x: number) => Math.abs(ch['cam.x'] - x) < 42;

      // --- The stream ----------------------------------------------------------------------------
      const here = looking(0), on = here ? smooth(ch.beam) : 0, head = lerp(START, END, ch.flow);
      if (on < 0.002) { beam.hide(0); beam.hide(1); } else {
        const len = (END - START) * on;
        beam.put(0, p.set(START + len / 2, 0, 0), IDENTITY, len, 0.62, 0.62, hue.x, 0.35, 0.55);
        const lit = ch.flow > 0.001 && ch.flow < 0.999 ? 1 : 0;
        if (lit) beam.put(1, p.set(head, 0, 0), IDENTITY, 0.8, 0.95, 0.95, hue.x, 0, 1.35); else beam.hide(1);
      }
      beam.commit();
      for (let l = 0; l < LAYERS; l++) for (let m = 0; m < 2; m++) {
        const k = l * 2 + m, show = here ? stagger(ch.blocks, k, LAYERS * 2) : 0, sign = m ? -1 : 1;
        const x = -((LAYERS - 1) * STEP) / 2 + l * STEP + (m ? 0.62 : -0.62);
        if (show < 0.002) { parts.hide(k); icons.hide(k); icons.hide(LAYERS * 2 + k); wires.hide(k * 2); wires.hide(k * 2 + 1); continue; }
        const size = stagger(ch.sizes, l, LAYERS, 0.6), norm = (m ? data.mlpNorm : data.attnNorm)[l];
        const near = clamp01(1 - Math.abs(head - x) / 1.1) * (ch.flow > 0.001 && ch.flow < 0.999 ? 1 : 0);
        // The shapes make room for bars: how much each part really adds.
        const h = 0.12 + (norm / longest) * 5.4, grown = h * smooth(size * 2 - 1);
        if (size < 0.5) parts.hide(k); else parts.put(k, p.set(x, sign * (0.75 + grown / 2), 0), IDENTITY, 1.12, grown, 1.12, m ? hue.w : hue.s, 0, 0.75);
        icons.put(k, { x, y: sign * 2.75, size: 1.75 * show * (1 - smooth(size * 2)), gain: 0.8 + 0.6 * near });
        icons.put(LAYERS * 2 + k, { x: x + 0.42, y: 0, z: 0.42, size: 0.95 * show * (1 - smooth(size * 2)), gain: 0.75 + 0.5 * near });
        parts.label(k, fmt(norm, 0), q.set(x, sign * (0.75 + h + 0.5), 0.3), camera.quaternion, 0, smooth(size * 3 - 2), 1.75);
        const gone = show * (1 - smooth(size * 3));
        wires.line(k * 2, a.set(x - 0.42, sign * 0.3, 0).clone(), b.set(x - 0.42, sign * 2.05, 0).clone(), 0.09, hue.x, gone, 0.3 * (1 - near));
        wires.line(k * 2 + 1, a.set(x + 0.42, sign * 2.05, 0).clone(), b.set(x + 0.42, sign * 0.3, 0).clone(), 0.09, m ? hue.w : hue.s, gone, 0.3 * (1 - near));
      }
      [0, 1].forEach((m) => icons.put(LAYERS * 4 + m, { x: START - 1.6, y: m ? -4.1 : 4.1, size: 1.6 * (here ? smooth(ch.sizes * 3 - 1) : 0) }));
      parts.commit(); wires.commit(); icons.commit();
      partNames.forEach((t, m) => t.place(p.set(START - 0.2, m ? -2.6 : 2.6, 0), here ? smooth(ch.blocks * 3) : 0, camera, 'right'));
      inName.place(p.set(START - 0.5, 0, 0), on, camera, 'right');

      // --- Token lanes -----------------------------------------------------------------------------
      const lane = looking(LANES_X) ? smooth(ch.lanes) : 0, W = 25, ATT = -4.4, MLP = 6.4;
      const D = 1.2, HALF = (D * L) / 2;
      if (lane < 0.002) card.hide(0);
      else card.put(0, p.set(LANES_X + ATT, 0, -0.45), IDENTITY, D * L * lane, 1.55 * L * lane, 0.14, hue.s, 0.72, 0.7);
      card.commit();
      // The real weights of one head. Each token keeps its own colour, so you see where it travels.
      if (lane < 0.5) net.hide(0); else net.put(0, weights, { x: LANES_X + ATT, y: 0, z: 0, dx: D, dy: 1.55, show: ch.mix, weave: 1, tokens: laneHues });
      net.commit();
      for (let i = 0; i < L; i++) {
        const y = laneY(i), tone = c.set(tokenHues[i % tokenHues.length]).clone();
        if (lane < 0.002) { lanes.hide(i); mlps.hide(i); pulses.hide(i); } else {
          lanes.put(i, p.set(LANES_X - W / 2 + (W * lane) / 2, y, 0), IDENTITY, W * lane, 0.16, 0.16, tone, 0.3, 0.8);
          const run = clamp01((ch.think * 1.5) - 0.2), x = lerp(-W / 2, ATT - HALF - 0.5, smooth(ch.mix * 5));
          const at = ch.think > 0 ? lerp(ATT + HALF + 0.5, W / 2 - 0.6, smooth(run)) : lerp(x, ATT + HALF + 0.5, smooth(ch.mix * 4 - 3));
          pulses.put(i, p.set(LANES_X + at, y, 0), IDENTITY, 0.6, 0.6, 0.6, tone, 0, 1.15);
          const busy = Math.max(0, 1 - Math.abs(at - MLP) / 2.2);
          mlps.put(i, p.set(LANES_X + MLP, y, 0), IDENTITY, 3.4 * lane, 1.2 * lane, 1.2 * lane, hue.w, 0, 0.75 + 0.55 * busy);
        }
        laneNames[i].place(p.set(LANES_X - W / 2 - 0.6, y, 0), lane, camera, 'right');
      }
      lanes.commit(); mlps.commit(); pulses.commit();
      laneParts.forEach((t, m) => t.place(p.set(LANES_X + (m ? MLP : ATT), 5.35, 0), lane, camera));

      // --- Inside one MLP --------------------------------------------------------------------------------
      const inside = looking(MLP_X);
      grids.visible = inside;
      if (inside) {
        grid(input, small, IN_X, hue.x, ch.inp, (i) => data.input[i], inMax);
        grid(hidden, big, 0, hue.w, ch.wide * (1 - ch.skip), (i) => lerp(data.pre[i], post[i] * 2 - preMax, ch.act), preMax, (i) => Math.max(0, post[i]) * 1.5 * ch.act);
        grid(output, small, OUT_X, hue.z, ch.out, (i) => data.output[i], outMax);
      }
      for (let s = 0; s < 4; s++) {
        const right = s > 1, up = s & 1 ? 1 : -1, g = (inside ? smooth(right ? ch.out * 2 : ch.wide * 2) : 0) * (1 - ch.skip);
        const x0 = (small.cols / 2) * S, y0 = (small.rows / 2) * S, x1 = (big.cols / 2) * S, y1 = (big.rows / 2) * S;
        if (right) frame.line(s, a.set(MLP_X + x1 + 0.1, up * y1, 0).clone(), b.set(MLP_X + OUT_X - x0 - 0.1, up * y0, 0).clone(), 0.06, hue.mute, g, 0.3);
        else frame.line(s, a.set(MLP_X + IN_X + x0 + 0.1, up * y0, 0).clone(), b.set(MLP_X - x1 - 0.1, up * y1, 0).clone(), 0.06, hue.mute, g, 0.3);
      }
      frame.commit();
      // One neuron reads all of the input; later the strongest few write into the output.
      const reading1 = inside ? ch.reads * (1 - ch.skip) : 0, writing = inside ? ch.writes : 0;
      const [hx, hy] = tile(byStrength[0]);
      for (let n = 0; n < 24; n++) {
        const col = n % 4, row = Math.floor(n / 4), ix = IN_X + (col - 1.5) * 1.5, iy = (2.5 - row) * 1.3;
        readLines.line(n, a.set(MLP_X + ix, iy, 0.3), b.set(MLP_X + hx, hy, 1.4), 0.035, hue.ink, smooth(reading1 * 2 - n / 24), 0.25);
        const from = tile(byStrength[n % 6]), ox = OUT_X + (col - 1.5) * 1.5;
        writeLines.line(n, a.set(MLP_X + from[0], from[1], 1.6), b.set(MLP_X + ox, iy, 0.3), 0.035, hue.z, smooth(writing * 2 - n / 24), 0.15);
      }
      readLines.commit(); writeLines.commit();
      sizes[0].place(p.set(MLP_X + IN_X, -4.8, 0), inside ? smooth(ch.inp * 3) : 0, camera);
      sizes[1].place(p.set(MLP_X, -6.7, 0), inside ? smooth(ch.wide * 3) * (1 - smooth(ch.act * 3)) * (1 - ch.skip) : 0, camera);
      oneMatrix.place(p.set(MLP_X, 0, 1), inside ? ch.skip : 0, camera);
      activeTag.place(p.set(MLP_X, -6.7, 0), inside ? smooth(ch.act * 3 - 2) : 0, camera);
      sizes[2].place(p.set(MLP_X + OUT_X, -4.8, 0), inside ? smooth(ch.out * 3) : 0, camera);

      // --- The tiny MLP ------------------------------------------------------------------------------------
      const atToy = looking(TOY_X), one = atToy ? ch.toyOne : 0, send = atToy ? ch.toyWrite : 0, sum = atToy ? ch.toySum : 0;
      const reading1n = smooth(one * 8) * (1 - smooth(ch.toyAll * 8)), focus = Math.max(reading1n, smooth(send * 8)); // everything else steps back while one neuron is followed
      const node = (i: number, x: number, y: number, show: number, value: number | null, color: THREE.Color, max: number, dim: number, off = false) => {
        if (show < 0.004) { nodes.hide(i); return; }
        const d = 1.6 * show;
        if (value === null) c.copy(color).multiplyScalar(0.35); else valueColor(color, value, max, c);
        if (off) c.multiplyScalar(0.3);
        nodes.put(i, p.set(TOY_X + x, y, 0), IDENTITY, d, d, 0.6, c, dim);
        // Dark print only on a disc that is still light after dimming.
        const light = (0.21 * c.r + 0.72 * c.g + 0.07 * c.b) * (1 - dim * 0.86) > 0.22;
        nodes.label(i, value === null ? '' : shown(value), q.set(TOY_X + x, y, 0), IDENTITY, 0.31, show * (1 - dim * 0.35), 1.35, light);
      };
      for (let i = 0; i < 3; i++) node(i, IN, inY(i), atToy ? stagger(ch.toy, i, 3, 0.5) : 0, ch.toyIn > 0.5 ? toyX[i] : null, hue.x, 2, 0);
      for (let n = 0; n < 6; n++) {
        // The number on a neuron turns into its activation: the disc closes up, and the new value is swapped in half way.
        const gate = stagger(ch.toyGate, n, 6, 0.6), turned = gate > 0.5, flat = Math.abs(Math.cos(Math.PI * gate));
        const known = atToy && (stagger(ch.toyAll, n, 6, 0.6) > 0.5 || (n === 0 && (one > 0.97 || ch.toyAll > 0))), show = atToy ? stagger(ch.toy, n, 6, 0.5) : 0;
        node(3 + n, 0, nY(n), show * (gate > 0 && gate < 1 ? Math.max(0.08, flat) : 1), known ? (turned ? toyAct[n] : toyPre[n]) : null, hue.w, turned ? 2 : 4, n ? focus * 0.75 : 0, turned && toyAct[n] < 0.1);
      }
      for (let j = 0; j < 3; j++) {
        const g = stagger(sum, j, 3, 0.4);
        node(9 + j, OUT, inY(j), atToy ? stagger(ch.toy, j, 3, 0.5) : 0, g > 0.5 ? toyOut[j] : null, hue.z, 3, 0);
      }
      nodes.commit();
      for (let n = 0; n < 6; n++) for (let k = 0; k < 3; k++) {
        const e = n * 3 + k, g = atToy ? smooth(ch.toy * 2 - 0.6 - e / 40) : 0, mine = n === 0;
        const reading2 = mine ? reading1n * (1 - smooth(send * 8)) : 0, writing2 = mine ? smooth(send * 8) : 0;
        edges.line(e, a.set(TOY_X + IN + 0.85, inY(k), -0.1), b.set(TOY_X - 0.85, nY(n), -0.1), 0.05 + 0.08 * reading2, hue.w, g, lerp(0.35 + focus * 0.45, 0, reading2), 0.6 + Math.abs(READ[n][k]) * 0.3);
        edges.line(18 + e, a.set(TOY_X + 0.85, nY(n), -0.1), b.set(TOY_X + OUT - 0.85, inY(k), -0.1), 0.05 + 0.08 * writing2, hue.w, g, lerp(0.35 + focus * 0.45, 0, writing2), sum > 0 ? 0.4 + Math.abs(toyAct[n]) * 0.6 : 0.6 + Math.abs(WRITE[n][k]) * 0.3);
      }
      edges.commit();
      const oneOn = reading1n * (1 - smooth(send * 8)), top0 = nY(0);
      for (let i = 0; i < 3; i++) weightTags[i].place(p.set(TOY_X + IN * 0.74, lerp(inY(i), top0, 0.26) + 0.5, 0.3), atToy ? oneOn * smooth(one * 4 - 0.4 - i * 0.6) : 0, camera);
      readSum.place(p.set(TOY_X, top0 + 1.55, 0.3), atToy ? oneOn * smooth(one * 4 - 3) : 0, camera);
      const sending = smooth(send * 8);
      for (let j = 0; j < 3; j++) {
        writeTags[j].place(p.set(TOY_X + OUT * 0.74, lerp(inY(j), top0, 0.26) + 0.5, 0.3), atToy ? sending * smooth(send * 3 - 0.3) : 0, camera);
        sendTags[j].place(p.set(TOY_X + OUT + 2.2, inY(j), 0.3), atToy ? sending * smooth(send * 3 - 1.8) : 0, camera);
      }
      toyNames.forEach((t, i) => t.place(p.set(TOY_X + [IN, 0, OUT][i], [-4.9, -6.2, -4.9][i], 0), atToy ? smooth(ch.toy * 2 - 1) : 0, camera));

      // --- GELU ----------------------------------------------------------------------------------------------
      const atGelu = looking(GELU_X), gx = (x: number) => GELU_X + 2 + x * CURVE.sx;
      curve.visible = atGelu && ch.curve > 0.001;
      tube.setDrawRange(0, Math.floor(tube.index!.count * smooth(ch.curve) / 60) * 60);
      bins.forEach((k, i) => {
        const g = atGelu ? stagger(ch.hist, i, bins.length, 0.7) : 0, h = (k.n / fullest) * 6 * g;
        if (h < 0.01) { hist.hide(i); return; }
        hist.put(i, p.set(gx(k.x), h / 2, -0.7), IDENTITY, BIN * CURVE.sx * 0.9, h, 0.7, hue.w, k.x < 0 ? 0.62 : 0.1, 0.8);
      });
      hist.commit();
      const ax = atGelu ? smooth(ch.curve * 2) : 0, inX = ch.probe, outY = gelu(inX), bl = atGelu ? smooth(ch.ball) : 0;
      axes.line(0, a.set(gx(CURVE.from), 0, 0).clone(), b.set(gx(CURVE.to), 0, 0).clone(), 0.05, hue.mute, ax, 0.2);
      axes.line(1, a.set(gx(0), -0.6, 0).clone(), b.set(gx(0), 7.6, 0).clone(), 0.05, hue.mute, ax, 0.2);
      axes.line(2, a.set(gx(inX), 0, 0.1).clone(), b.set(gx(inX), outY * CURVE.sy, 0.1).clone(), 0.07, hue.z, bl);
      axes.commit();
      if (bl < 0.01) ball.hide(0); else ball.put(0, p.set(gx(inX), outY * CURVE.sy, 0.1), IDENTITY, 0.5 * bl, 0.5 * bl, 0.5 * bl, hue.z, 0, 1.2);
      ball.commit();
      if (bl > 0) reading.set([{ text: fmt(inX, 1), font: fonts.mono }, { text: ' → ', color: theme.mute }, { text: fmt(outY), color: theme.z, font: fonts.mono }]);
      reading.place(p.set(gx(inX) - 0.5, outY * CURVE.sy + 0.95, 0.4), bl, camera, inX > 0.4 ? 'right' : 'center');
      [-4, -2, 0, 2].forEach((v, i) => axisNames[i].place(p.set(gx(v) - (v ? 0 : 0.4), -0.75, 0), ax, camera));

      // --- Logit lens ---------------------------------------------------------------------------------------------
      const atLens = looking(LENS_X);
      data.lens.forEach((l, i) => {
        // The bars change meaning half way: they drop flat, and rise again as the probability of one word.
        const turned = ch.towerView > 0.5, value = turned ? l.tower : l.p, flat = Math.abs(Math.cos(Math.PI * ch.towerView));
        const g = atLens ? stagger(ch.lens, i, G, 0.8) : 0, x = LENS_X + (i - (G - 1) / 2) * 2.5, h = Math.max(0.05, value * 6.4 * flat) * g, tower = turned || l.top === ' tower';
        if (g < 0.002) lens.hide(i);
        else {
          lens.put(i, p.set(x, h / 2, 0), IDENTITY, 1.5, h, 1.5, tower ? hue.z : hue.mute, 0, tower ? 0.9 : 0.75);
          lens.label(i, pct(value), q.set(x, h + valueLift(camera, 1.5) + 0.05, 0), camera.quaternion, 0, flat < 0.3 ? 0 : g, 1.95);
        }
        guesses[i].place(q.set(x + 0.4, -0.7, 0.9), g * (turned ? 0 : 1), camera, 'right', 32);
        stops[i].place(q.set(x, -3.1, 0.9), g, camera);
      });
      lens.commit();
      after.set([{ text: ch.towerView > 0.5 ? 'probability of “tower”, by blocks passed' : 'blocks passed', color: theme.mute, weight: 500 }]);
      after.place(q.set(LENS_X, -4.1, 0.9), atLens ? smooth(ch.lens * 3) : 0, camera);

      // --- The stream grows --------------------------------------------------------------------------------------------
      const atGrow = looking(GROW_X), longestStream = Math.max(...data.streamNorm);
      data.streamNorm.forEach((v, i) => {
        const g = atGrow ? stagger(ch.grow, i, S_N, 0.85) : 0, x = GROW_X + (i - (S_N - 1) / 2) * 1.9, h = Math.max(0.05, (v / longestStream) * 8) * g;
        if (g < 0.002) grown.hide(i);
        else {
          grown.put(i, p.set(x, h / 2, 0), IDENTITY, 1.2, h, 1.2, hue.x, 0.15, 0.85);
          grown.label(i, fmt(v, v < 10 ? 1 : 0), q.set(x, h + valueLift(camera, 1.2) + 0.1, 0), camera.quaternion, 0, g, 1.7);
        }
        grownAt[i].place(q.set(x, -0.8, 0.9), g, camera);
      });
      grown.commit();
      grownName.place(q.set(GROW_X, -2, 0.9), atGrow ? smooth(ch.grow * 3) : 0, camera);

      // --- LayerNorm ---------------------------------------------------------------------------------------------------
      const atNorm = looking(NORM_X), TILE = 26 / 768;
      rows.forEach((v, r) => {
        const reveal = atNorm ? (r ? ch.lnOut : ch.ln) : 0, mid = r ? -4.2 : 1.9, zoom = r ? lerp(1, 10, ch.lnZoom) : 1;
        v.forEach((value, i) => {
          const g = stagger(reveal, i, 768, 0.8), h = value * UNIT * zoom * g;
          if (g < 0.002) rowCells[r].hide(i);
          else rowCells[r].put(i, p.set(NORM_X - 13 + i * TILE, mid + h / 2, 0), IDENTITY, TILE, Math.max(0.02, Math.abs(h)), 0.2, hue.x, r ? 0 : 0.25, r ? 1.25 : 0.9);
        });
        rowCells[r].commit();
        rowTags[r].place(p.set(NORM_X - 9, mid + (r ? 2.3 : 4.6), 0), smooth(reveal * 3), camera, 'left');
      });
      zoomTag.place(p.set(NORM_X + 9, -1.9, 0), atNorm ? smooth(ch.lnZoom * 3 - 2) : 0, camera);

      // --- The strongest neurons ----------------------------------------------------------------------------------------
      const atTop = looking(TOP_X);
      strongest.forEach((v, i) => {
        const g = atTop ? stagger(ch.top, i, TOP, 0.85) : 0, x = TOP_X + (i - (TOP - 1) / 2) * 0.19, h = Math.max(0.03, (v / strongest[0]) * 7) * g;
        if (g < 0.002) topBars.hide(i); else topBars.put(i, p.set(x, h / 2, 0), IDENTITY, 0.14, h, 0.6, v > 1 ? hue.z : hue.w, 0, v > 0.1 ? 1 : 0.7);
      });
      topBars.commit();
      topTags[0].place(p.set(TOP_X - 9.5, 6.4, 0), atTop ? smooth(ch.top * 3 - 1) : 0, camera, 'left');
      topTags[1].place(p.set(TOP_X - 9.5, 5, 0), atTop ? smooth(ch.top * 3 - 2) : 0, camera, 'left');
      topTags[2].place(p.set(TOP_X, -1, 0.5), atTop ? smooth(ch.top * 3) : 0, camera);

      // --- ReLU beside GELU: flat up to zero, then the diagonal ------------------------------------------------------
      const rl = looking(GELU_X) ? smooth(ch.relu) : 0;
      reluLine.line(0, a.set(gx(CURVE.from), 0, 0.15).clone(), b.set(gx(0), 0, 0.15).clone(), 0.11, hue.mute, rl);
      reluLine.line(1, a.set(gx(0), 0, 0.15).clone(), b.set(gx(CURVE.to), CURVE.to * CURVE.sy, 0.15).clone(), 0.11, hue.mute, rl);
      reluLine.commit();
      reluName.place(p.set(gx(1.6) - 0.6, 1.6 * CURVE.sy + 0.4, 0.3), rl, camera, 'right');

      // --- Parameters ------------------------------------------------------------------------------------------------
      const atParams = looking(PARAM_X);
      shares.forEach((s, i) => {
        const g = atParams ? stagger(ch.params, i, shares.length) : 0, x = PARAM_X + (i - 1.5) * 4.6, h = Math.max(0.05, (s.n / data.params.mlp) * 6) * g;
        if (g < 0.002) bars.hide(i);
        else {
          bars.put(i, p.set(x, h / 2, 0), IDENTITY, 2.4, h, 2.4, hue.w, i ? 0.3 : 0, 0.95);
          bars.label(i, `${fmt(s.n / 1e6, 1)}M`, q.set(x, h + valueLift(camera, 2.4) + 0.15, 0), camera.quaternion, 0, g, 2.9);
        }
        s.tag.place(q.set(x, -0.9, 1.3), g, camera);
        percents[i].place(q.set(x, -1.9, 1.3), g, camera);
        const k = s.tag === shares[2].tag ? 0 : i === 0 ? 1 : -1; // attention and MLP also per block
        if (k >= 0) perBlock[k].place(q.set(x, h + 2, 0), atParams ? ch.per : 0, camera);
      });
      bars.commit();
    };
  },
};
