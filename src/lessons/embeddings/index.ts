import * as THREE from 'three';
import type { Lesson } from '../../engine/lesson.ts';
import { fmt, Tag } from '../../engine/text.ts';
import { fonts, theme, tokenHues } from '../../engine/theme.ts';
import { lerp, smooth, stagger } from '../../engine/timeline.ts';
import { period, rotate, selfScore, thetas } from '../../math/rope.ts';
import { Cells, IDENTITY, valueColor, valueLift } from '../../objects/Cells.ts';
import { loadData } from '../data.ts';

/** Written by tools/export_series.py from the real model. */
interface EmbeddingData {
  groups: string[]; words: Array<{ w: string; g: string; p: number[] }>;
  nearest: Array<{ token: string; cos: number }>;
  tokens: string[]; ids: number[]; wte: number[][]; wpe: number[][]; positions: number[][];
  order: { a: string[]; b: string[] } & Record<'without' | 'with', { a: number[]; b: number[]; change: number }>;
}

// Each part of the lecture has its own place in the scene.
const CLOUD_X = 80, NEAR_X = 150, ORDER_X = 215, ADD_X = 290, PATH_X = 370, TURN_X = 440, PAIR_X = 505, SPEED_X = 580, KERNEL_X = 660;
const VOCAB = 50257;
const THETA = Math.PI / 8; // the turn per position on the big discs
const HEAD = 64, PAIRS = [0, 4, 8, 12, 16], SPAN = 64;
const ANGLES = thetas(HEAD);
const GRID = 25;
const Q0 = (100 * Math.PI) / 180, K0 = Math.PI;

export const embeddingsLesson: Lesson = {
  id: 'embeddings',
  title: 'Embeddings and position',
  summary: 'A learned vector for every token, why order needs help, GPT-2’s position vectors, and RoPE.',
  channels: { table: 0, rows: 0, names: 0, pick: 0, row: 0, lit: 0, group: 0, cloud: 0, spin: 0, near: 0, order: 0, posOn: 0, show: 0, add: 0, path: 0, pathSpin: 0, turnIn: 0, turn: 0, pair: 0, m: 4, n: 0, speed: 0, run: 0, kernel: 0, band: 0 },
  firstShot: { x: 1.6, y: 0.3, z: 0, r: 46, az: -14, el: 7 },
  steps: [
    {
      id: 'ids', title: 'A number is only a name',
      notes: 'Last time, our sentence became seven numbers: 464, 1402, 9379 and so on. Those numbers carry no meaning. Token 464 is not smaller or weaker than token 465, and the two have nothing in common. A number is only a name. To compute with words we need something where near and far mean something: a list of numbers, a vector.',
      shot: { x: 1.6, y: 0.3, z: 0, r: 46, az: -6, el: 9 }, shotDur: 20,
      moves: [{ ch: 'table', to: 1, at: 2, dur: 2 }, { ch: 'names', to: 1, at: 5, dur: 8, ease: 'linear' }],
    },
    {
      id: 'lookup', title: 'Each token gets its own row', formula: 'emb.lookup',
      notes: 'The first layer is a table with one row for each of the 50,257 tokens. The number of a token says which row to take. That is all: there is no calculation. The token 464 takes row 464. Each row is 768 numbers long; here you see the first 24 of them. Brighter means a larger value. Seven tokens, seven rows, and the sentence is now a small grid of numbers.',
      shot: { x: 1.6, y: 0.3, z: 0, r: 46, az: -16, el: 7 }, shotDur: 12,
      moves: [{ ch: 'rows', to: 1, at: 2, dur: 14, ease: 'linear' }],
    },
    {
      id: 'onehot', title: 'It is a matrix product in disguise', formula: 'emb.onehot',
      notes: 'You will often see this written as a matrix product. Take a vector with 50,257 entries, all zero except a single one at the position of the token, and multiply it by the table. Every row is multiplied by zero except one, which passes through. So looking up a row and multiplying by this one hot vector are the same thing. Code does the lookup because it is far cheaper.',
      shot: { x: 0.6, y: 0.3, z: 0, r: 42, az: -10, el: 8 }, shotDur: 24,
      moves: [{ ch: 'row', to: 0, at: 0, dur: 0.1 }, { ch: 'pick', to: 1, at: 2, dur: 0.8 }, { ch: 'row', to: 1, at: 5.2, dur: 0.9 }, { ch: 'row', to: 2, at: 8.4, dur: 0.9 }, { ch: 'row', to: 3, at: 11.600000000000001, dur: 0.9 }, { ch: 'row', to: 4, at: 14.8, dur: 0.9 }, { ch: 'row', to: 5, at: 18.0, dur: 0.9 }, { ch: 'row', to: 6, at: 21.200000000000003, dur: 0.9 }],
    },
    {
      id: 'size', title: 'A very large table',
      notes: 'This table is big: 50,257 rows times 768 numbers is about 38.6 million parameters. That is 31 percent of all of GPT-2 small, before it has done any thinking. And the same table is used a second time at the very end of the model, to turn the final vector back into a score for every token. One table, two jobs.',
      shot: { x: 1.6, y: 0.3, z: 0, r: 50, az: -4, el: 11 }, shotDur: 24,
      moves: [{ ch: 'pick', to: 0, at: 0, dur: 0.8 }],
    },
    {
      id: 'learned', title: 'Nobody writes these numbers',
      notes: 'Where do the numbers come from? At the start of training every row is random noise. The model then predicts the next word, sees how wrong it was, and nudges every number it used a little in the direction that would have helped. After billions of words, the rows have moved to places that are useful. No person ever said what any of the 768 numbers should mean.',
      shot: { x: 0, y: 0.5, z: 0, r: 47, az: -18, el: 6 }, shotDur: 24,
      moves: [{ ch: 'row', to: 2, at: 0, dur: 0.1 }, { ch: 'pick', to: 1, at: 3, dur: 0.8 }, { ch: 'row', to: 3, at: 6.4, dur: 0.9 }, { ch: 'row', to: 5, at: 9.8, dur: 0.9 }, { ch: 'row', to: 6, at: 13.2, dur: 0.9 }, { ch: 'row', to: 1, at: 16.6, dur: 0.9 }, { ch: 'row', to: 4, at: 20.0, dur: 0.9 }],
    },
    {
      id: 'space', title: 'Similar words end up close together', formula: 'emb.cos',
      notes: 'Sixty words, each placed by its real GPT-2 vector. We cannot draw 768 dimensions, so this is the best three dimensional shadow of them, which keeps 28 percent of the spread. Even this shadow has structure. Words of one kind gather together: the animals in one region, the numbers in another, countries, colours and actions in theirs. Nobody told the model about any of these groups.',
      shot: { x: CLOUD_X - 3, y: 0, z: 0, r: 40, az: -14, el: 10 }, shotDur: 2.8,
      moves: [{ ch: 'pick', to: 0, at: 0, dur: 0.5 }, { ch: 'cloud', to: 1, at: 2.5, dur: 8, ease: 'linear' }, { ch: 'spin', to: 0.4, at: 2.5, dur: 20, ease: 'linear' }],
    },
    {
      id: 'groups', title: 'One kind at a time', formula: 'emb.cos',
      notes: 'Let us light them up one group at a time. First the animals. Then the numbers, the countries, the colours and the actions. In the full 768 dimensions we checked every word: its nearest neighbour among the other 59 is always from its own group. All sixty of them, without exception.',
      moves: [{ ch: 'group', to: 0, at: 0, dur: 0.1 }, { ch: 'lit', to: 1, at: 2, dur: 0.8 }, { ch: 'group', to: 1, at: 3.8, dur: 0.9 }, { ch: 'group', to: 2, at: 5.6, dur: 0.9 }, { ch: 'group', to: 3, at: 7.4, dur: 0.9 }, { ch: 'group', to: 4, at: 9.2, dur: 0.9 }, { ch: 'spin', to: 0.7, at: 0, dur: 22, ease: 'linear' }],
    },
    {
      id: 'direction', title: 'Directions carry meaning', formula: 'emb.cos',
      notes: 'What does close mean for vectors? We compare the direction they point in, not their length. The measure is the cosine: the dot product divided by both lengths. It is 1 when two arrows point the same way, and 0 when they are at right angles. In GPT-2 even two random tokens score about 0.27, so what counts is how far above that a pair is. Attention, which comes next in the series, is built from exactly this kind of dot product, so directions are the language of the model.',
      shot: { x: CLOUD_X - 3, y: 0, z: 0, r: 36, az: -4, el: 16 }, shotDur: 24,
      moves: [{ ch: 'lit', to: 0, at: 0, dur: 0.8 }, { ch: 'spin', to: 1, at: 0, dur: 24, ease: 'linear' }],
    },
    {
      id: 'near', title: 'The neighbours of “robot”', formula: 'emb.cos',
      notes: 'Now we ask the full table a question. Which of the 50,257 rows point in the direction most similar to the word robot, with a space in front? The plural comes first at 0.81. Then robotic, then the capitalised Robot, then robotics. To the tokenizer these are unrelated numbers. Training brought their vectors back together, because they appear in similar places.',
      shot: { x: NEAR_X - 1, y: 2.6, z: 0, r: 34, az: -13, el: 9 }, shotDur: 2.6,
      moves: [{ ch: 'near', to: 1, at: 2, dur: 9, ease: 'linear' }],
    },
    {
      id: 'fixed_row', title: 'One token, one row',
      notes: 'Notice one limit. The table holds exactly one vector for each token. Whatever sentence the word appears in, it starts with the same row. The word bank is the same vector beside a river and beside money. Here, The with a capital and the with a space are two tokens, so two rows. Telling meanings apart by context is left to the layers that follow.',
      shot: { x: 1.6, y: 0.3, z: 0, r: 44, az: -12, el: 9 }, shotDur: 3,
      moves: [{ ch: 'cloud', to: 0, at: 0, dur: 0.6 }, { ch: 'near', to: 0, at: 0, dur: 0.6 }, { ch: 'row', to: 0, at: 0, dur: 0.1 }, { ch: 'pick', to: 1, at: 2.5, dur: 0.8 }, { ch: 'row', to: 4, at: 6.5, dur: 0.9 }, { ch: 'row', to: 0, at: 10.5, dur: 0.9 }, { ch: 'row', to: 4, at: 14.5, dur: 0.9 }],
    },
    {
      id: 'order', title: 'Attention cannot see the order', formula: 'emb.order',
      notes: 'Next problem: order. These two sentences use the same words, and mean opposite things. We ran GPT-2\'s first attention layer on both, without any position information, and looked at the output for the last word, again. The twelve numbers below are identical for the two sentences. The layer cannot tell who bites whom.',
      shot: { x: ORDER_X - 0.8, y: 0.1, z: 0, r: 35, az: -8, el: 6 }, shotDur: 2.6,
      moves: [{ ch: 'pick', to: 0, at: 0, dur: 0.5 }, { ch: 'order', to: 1, at: 2.5, dur: 10, ease: 'linear' }],
    },
    {
      id: 'why_sum', title: 'A sum has no order', formula: 'emb.order',
      notes: 'Why? Attention builds its result as a weighted sum of value vectors. The weights depend on what the words are, not on where they stand, and a sum gives the same answer in any order. Swapping dog and man only swaps two terms of the sum. A causal mask helps a little, since a word sees only earlier ones, but then order can only be worked out indirectly.',
      shot: { x: ORDER_X - 0.8, y: 0.1, z: 0, r: 32, az: -16, el: 11 }, shotDur: 24,
      moves: [],
    },
    {
      id: 'fixed', title: 'With positions, the two differ', formula: 'emb.add',
      notes: 'The repair is to tell the model where each token is. GPT-2 adds a second vector, one for each position, before the first layer. Watch the numbers change. Now the output for again differs between the two sentences, by about 7 percent. The two orders no longer look the same, and later layers can build on that difference.',
      shot: { x: ORDER_X - 0.8, y: 0.1, z: 0, r: 34, az: -4, el: 7 }, shotDur: 14,
      moves: [{ ch: 'posOn', to: 1, at: 10, dur: 3 }],
    },
    {
      id: 'add', title: 'GPT-2 adds a vector for each position', formula: 'emb.add',
      notes: 'Here is that addition for our own sentence. Above, the seven token rows. Below, seven rows from a second table: one for position 0, one for position 1, and so on. They are added together, number by number, and nothing else happens. The result is what enters the first block of the model. From now on we call it x.',
      shot: { x: ADD_X - 0.6, y: 0.2, z: 0, r: 41, az: -12, el: 7 }, shotDur: 2.8,
      moves: [{ ch: 'show', to: 1, at: 2, dur: 4 }, { ch: 'add', to: 1, at: 13, dur: 4 }],
    },
    {
      id: 'path', title: 'What training found: a spiral', formula: 'emb.path',
      notes: 'What did training put into the position table? These are the real position vectors, every fourth one of the 1,024, shown in three dimensions, which hold 90 percent of their spread. They began as random numbers. After training, neighbouring positions lie next to each other on a smooth curve that winds like a spiral. The model discovered that positions form a line.',
      shot: { x: PATH_X - 3.4, y: 0.2, z: 0, r: 38, az: -16, el: 14 }, shotDur: 2.8,
      moves: [{ ch: 'path', to: 1, at: 2, dur: 12, ease: 'linear' }, { ch: 'pathSpin', to: 0.6, at: 2, dur: 20, ease: 'linear' }],
    },
    {
      id: 'limit', title: 'Where the table ends',
      notes: 'This design has a weakness you can see in the picture. The table stops at 1,024 positions, and so does the curve. GPT-2 has a learned vector for those positions and for no others, so it cannot read a longer text at all. Newer models wanted something that does not depend on a fixed table. That leads to the most common method today.',
      shot: { x: PATH_X - 3.4, y: 0.2, z: 0, r: 34, az: -4, el: 22 }, shotDur: 24,
      moves: [{ ch: 'pathSpin', to: 1, at: 0, dur: 24, ease: 'linear' }],
    },
    {
      id: 'turn', title: 'RoPE: turn the vector instead', formula: 'emb.rotate',
      notes: 'It is called rotary position embedding, or RoPE, and Llama and many other models use it. Nothing is added to the embedding. Instead, inside every layer, the query and the key are cut into pairs of numbers, and each pair is read as an arrow on a disc. The position of the token turns the arrow: one equal step for each place.',
      shot: { x: TURN_X - 0.4, y: -0.3, z: 0, r: 37, az: -12, el: 7 }, shotDur: 2.8,
      moves: [{ ch: 'turnIn', to: 1, at: 2, dur: 6, ease: 'linear' }, { ch: 'turn', to: 1, at: 10, dur: 8 }],
    },
    {
      id: 'relative', title: 'Only the distance matters', formula: 'emb.relative',
      notes: 'Now the reason this works so well. Here is a query at position 4 and a key at position 0. Watch what happens when we move both of them along by six places. Both arrows turn, by the same amount. The angle between them does not change, and so the score does not change either, however far along the text we are.',
      shot: { x: PAIR_X + 1.6, y: 0, z: 0, r: 31, az: -10, el: 6 }, shotDur: 2.6,
      moves: [{ ch: 'pair', to: 1, at: 1.5, dur: 2 }, { ch: 'm', to: 10, at: 8.5, dur: 12, ease: 'linear' }, { ch: 'n', to: 6, at: 8.5, dur: 12, ease: 'linear' }],
    },
    {
      id: 'distance', title: 'Move one, and the score changes', formula: 'emb.relative',
      notes: 'Now move only the key. The angle between the two arrows changes, and the score changes with it. So the score between two tokens depends on how far apart they are, not on where in the text they sit. A pattern learned at the start of a document, such as look three words back, works just as well on page forty.',
      shot: { x: PAIR_X + 1.6, y: 0.5, z: 0, r: 29, az: -4, el: 9 }, shotDur: 22,
      moves: [{ ch: 'n', to: 9, at: 3, dur: 6, ease: 'linear' }, { ch: 'n', to: 2, at: 12, dur: 8, ease: 'linear' }],
    },
    {
      id: 'speeds', title: 'Each pair turns at its own speed', formula: 'emb.theta',
      notes: 'One disc is not enough, since a full turn would make far positions look like near ones. A head of 64 dimensions has 32 pairs, each turning at its own speed. Here are five of them over 64 tokens. The first needs about 6 tokens for a full turn. The slowest one shown needs 628. In the original recipe the speeds fall away smoothly from the first pair to the last.',
      shot: { x: SPEED_X + 0.6, y: -0.2, z: 0, r: 46, az: -18, el: 9 }, shotDur: 2.8,
      moves: [{ ch: 'speed', to: 1, at: 1.5, dur: 3, ease: 'linear' }, { ch: 'run', to: SPAN, at: 5, dur: 18, ease: 'linear' }],
    },
    {
      id: 'kernel', title: 'Distance is built into the score', formula: 'emb.kernel',
      notes: 'Put all the pairs together. Give every token the same query and key, so that only position is left, and compute the score for every pair of positions. The result is this landscape. It is highest along the diagonal, where the distance is zero. Every diagonal has one height, because the same distance always gives the same score.',
      shot: { x: KERNEL_X - 1.5, y: -1.1, z: 0, r: 58, az: 34, el: 26 }, shotDur: 3,
      moves: [{ ch: 'kernel', to: 1, at: 2, dur: 9, ease: 'linear' }, { ch: 'band', to: 1, at: 14, dur: 3 }],
    },
    {
      id: 'recap', title: 'Words and places',
      notes: 'To sum up. A token is looked up in a learned table and becomes a vector, and directions in that space carry meaning. Position has to be supplied separately: GPT-2 adds a learned vector for each place, and newer models turn the query and key by an angle instead. RoPE learns nothing and is never applied to values. Next: what queries, keys and values are.',
      shot: { x: KERNEL_X - 1.5, y: -1.1, z: 0, r: 56, az: 4, el: 34 }, shotDur: 26,
      moves: [],
    },
  ],
  controls: [
    { ch: 'm', label: 'Position of the query', min: 0, max: 16, step: 1, from: 'relative' },
    { ch: 'n', label: 'Position of the key', min: 0, max: 16, step: 1, from: 'relative' },
  ],

  async create({ root, camera }) {
    const data = await loadData<EmbeddingData>('embeddings');
    const T = data.tokens.length, C = data.wte[0].length;
    const hue = Object.fromEntries((['x', 'w', 'p', 'q', 'k', 's', 'z', 'mute'] as const).map((h) => [h, new THREE.Color(theme[h])])) as Record<'x' | 'w' | 'p' | 'q' | 'k' | 's' | 'z' | 'mute', THREE.Color>;
    const p = new THREE.Vector3(), q = new THREE.Vector3(), a = new THREE.Vector3(), c = new THREE.Color();
    const mono = (text: string, color: string = theme.mute) => [{ text, color, font: fonts.mono, weight: 500 }];
    const shown = (on: number) => smooth((on - 0.55) / 0.45);
    const span = (m: number[][]) => m.flat().map(Math.abs).sort((x, y) => x - y)[Math.floor(m.flat().length * 0.97)]; // a few outliers must not darken the rest
    const eMax = span(data.wte), pMax = span(data.wpe), sum = data.wte.map((r, t) => r.map((v, i) => v + data.wpe[t][i])), sMax = span(sum);

    // --- Table lookup ---------------------------------------------------------------------------------
    const TABLE = { x: -10.6, w: 3, h: 12 }, CELL = 0.74, ROWS_X = -5.4;
    const table = new Cells(root, 1 + T, { plain: true });
    const lookup = new Cells(root, T * C, { plain: true });
    const wires = new Cells(root, T, { plain: true });
    const tableTag = new Tag(root, [{ text: 'W', color: theme.w }, { text: 'E', color: theme.w, size: 0.6, dy: 0.12 }], 1.2);
    const rowNames = data.tokens.map((t, i) => new Tag(root, [{ text: t.trim() }, { text: `  ${data.ids[i]}`, color: theme.mute, size: 0.8, font: fonts.mono, weight: 500 }], 0.8));
    const tableY = (id: number) => TABLE.h * (0.5 - id / VOCAB);
    const rowY = (t: number) => ((T - 1) / 2 - t) * 1.66;

    // --- Word cloud -------------------------------------------------------------------------------------
    const dots = new Cells(root, data.words.length);
    // One name beside each cluster, with a few of its words: names on the dots themselves cannot be read.
    const groupTags = data.groups.map((g, i) => new Tag(root, [{ text: g, color: tokenHues[i] }, { text: `   ${data.words.filter((w) => w.g === g).slice(0, 2).map((w) => w.w).join(', ')} …`, color: theme.mute, size: 0.75 }], 0.95, true));
    const nearBars = new Cells(root, data.nearest.length, { text: true, shadow: true });
    const nearTags = data.nearest.map((t) => new Tag(root, t.token.trim(), 0.7));

    // --- Order --------------------------------------------------------------------------------------------
    const sides = [data.order.a, data.order.b], OUT = data.order.without.a.length;
    const said = new Cells(root, 8, { text: true, slot: 560 });
    const flows = new Cells(root, 8, { plain: true });
    const outs = new Cells(root, 2 * OUT, { text: true });
    const again = new Tag(root, [{ text: 'output for “again”', color: theme.z }], 0.62);
    const changes = [data.order.without.change, data.order.with.change].map((v) => new Tag(root, v ? `all 768: ${fmt(v * 100, 1)}% apart` : 'identical', 0.9));
    const outMax = Math.max(...data.order.without.a.map(Math.abs), ...data.order.with.a.map(Math.abs), ...data.order.with.b.map(Math.abs));

    // --- Adding positions -----------------------------------------------------------------------------------
    const upper = new Cells(root, T * C, { plain: true }), lower = new Cells(root, T * C, { plain: true });
    const upperNames = data.tokens.map((t) => new Tag(root, t.trim(), 0.6));
    const lowerNames = data.tokens.map((_, t) => new Tag(root, [{ text: `position ${t}`, color: theme.p }], 0.6));
    const plus = new Tag(root, '+', 1.3);

    // --- The learned path --------------------------------------------------------------------------------------
    const N = data.positions.length, thread = new Cells(root, N, { plain: true });
    const stops = [0, 256, 512, 768, 1020].map((v) => ({ i: v / 4, tag: new Tag(root, `${v}`, 0.85, true), dot: v / 4 }));
    const beads = new Cells(root, stops.length);

    // --- Discs --------------------------------------------------------------------------------------------------
    const discGeo = new THREE.CylinderGeometry(1, 1, 0.12, 96).rotateX(Math.PI / 2);
    const discMat = new THREE.MeshStandardMaterial({ color: '#2a2f3a', roughness: 0.8 });
    const disc = () => { const d = new THREE.Mesh(discGeo, discMat); root.add(d); return d; };
    const small = Array.from({ length: 6 }, disc), big = disc();
    const arrows = new Cells(root, 24, { plain: true });
    const heads = new THREE.InstancedMesh(new THREE.ConeGeometry(0.5, 1, 32), new THREE.MeshStandardMaterial({ roughness: 0.5 }), 24);
    heads.instanceColor = new THREE.InstancedBufferAttribute(new Float32Array(72), 3);
    heads.frustumCulled = false;
    root.add(heads);
    const m4 = new THREE.Matrix4(), rot = new THREE.Quaternion(), UP = new THREE.Vector3(0, 1, 0);
    /** An arrow on the disc at (x, y), pointing at `angle`. */
    const arrow = (i: number, x: number, y: number, z: number, len: number, angle: number, color: THREE.Color, dim = 0, thick = 0.14) => {
      const [dx, dy] = rotate([1, 0], angle), tip = thick * 3.4;
      if (len < tip * 1.2) { arrows.hide(i); heads.setMatrixAt(i, m4.makeScale(0, 0, 0)); return; }
      arrows.line(i, a.clone().set(x, y, z), q.clone().set(x + dx * (len - tip), y + dy * (len - tip), z), thick, color, 1, dim);
      rot.setFromUnitVectors(UP, a.set(dx, dy, 0));
      heads.setMatrixAt(i, m4.compose(a.set(x + dx * (len - tip / 2), y + dy * (len - tip / 2), z), rot, q.set(thick * 2.6, tip, thick * 2.6)));
      heads.setColorAt(i, c.copy(color).lerp(new THREE.Color(theme.bg), dim * 0.86));
    };
    const turnNames = data.tokens.slice(0, 6).map((t) => new Tag(root, t.trim(), 0.8));
    const turnPos = data.tokens.slice(0, 6).map((_, m) => new Tag(root, [{ text: `position ${m}`, color: theme.p }], 0.6));
    const pairTags = Array.from({ length: 4 }, () => new Tag(root, ' ', 0.95));

    // --- Speeds ---------------------------------------------------------------------------------------------------
    const SEG = 420, LEN = 24, coils = new Cells(root, PAIRS.length * SEG, { plain: true });
    const hands = new Cells(root, PAIRS.length, { plain: true });
    const pairNames = PAIRS.map((i) => new Tag(root, [{ text: `pair ${i}`, color: theme.q }], 0.8));
    const periods = PAIRS.map((i) => new Tag(root, mono(`${fmt(period(ANGLES[i]), period(ANGLES[i]) < 100 ? 1 : 0)} tokens per turn`), 0.66));
    const axis = [0, 16, 32, 48, 64].map((v) => ({ v, tag: new Tag(root, [{ text: v ? `${v}` : 'token 0', color: theme.p }], 0.66) }));

    // --- Kernel -----------------------------------------------------------------------------------------------------
    const field = new Cells(root, GRID * GRID, { plain: true, shadow: true });
    const fieldNames = [new Tag(root, [{ text: 'position of the query m', color: theme.q }], 1), new Tag(root, [{ text: 'position of the key n', color: theme.k }], 1), new Tag(root, 'distance 0', 0.9), new Tag(root, 'distance 8', 0.9)];

    return (ch) => {
      const looking = (x: number) => Math.abs(ch['cam.x'] - x) < 40;

      // --- Table lookup ------------------------------------------------------------------------
      const at0 = looking(0), tb = at0 ? smooth(ch.table) : 0;
      if (tb < 0.002) table.hide(0);
      else table.put(0, p.set(TABLE.x, 0, 0), IDENTITY, TABLE.w, TABLE.h * tb, 0.6, hue.w, 0.45, 0.45);
      tableTag.place(p.set(TABLE.x, -TABLE.h / 2 + 1, 0.6), tb, camera);
      for (let t = 0; t < T; t++) {
        const on = at0 ? stagger(ch.rows, t, T, 0.75) : 0;
        const faded = 0.85 * (1 - Math.max(0, 1 - Math.abs(t - ch.row))), y0 = tableY(data.ids[t]), y1 = rowY(t), tone = c.set(tokenHues[t % tokenHues.length]).clone();
        if (on < 0.002) { table.hide(1 + t); wires.hide(t); } else {
          table.put(1 + t, p.set(TABLE.x, y0, 0.34), IDENTITY, TABLE.w * smooth(on * 3), 0.13, 0.12, tone, 0, 1.2);
          wires.line(t, p.set(TABLE.x + TABLE.w / 2, y0, 0.34), q.set(ROWS_X - 0.6, y1, 0), 0.07, tone, smooth(on * 2 - 0.3), lerp(0.25, faded, ch.pick));
        }
        for (let i = 0; i < C; i++) {
          const k = t * C + i, s = at0 ? stagger(Math.max(0, on * 1.6 - 0.6), i, C, 0.5) : 0;
          if (s < 0.002) { lookup.hide(k); continue; }
          lookup.put(k, p.set(ROWS_X + i * CELL, y1, 0), IDENTITY, CELL * 0.9 * s, 1.15 * s, 0.4 * s, valueColor(hue.x, data.wte[t][i], eMax, c), ch.pick * faded);
        }
        rowNames[t].place(p.set(ROWS_X + C * CELL + 0.1, y1, 0), Math.max(shown(on), at0 ? stagger(ch.names, t, T) : 0) * (1 - 0.7 * ch.pick * (faded > 0.4 ? 1 : 0)), camera, 'left');
      }
      table.commit(); wires.commit(); lookup.commit();

      // --- Word cloud --------------------------------------------------------------------------
      const atCloud = looking(CLOUD_X), sp = lerp(-0.75, 0, ch.spin);
      data.words.forEach((w, i) => {
        const on = atCloud ? stagger(ch.cloud, i, data.words.length, 0.7) : 0;
        if (on < 0.002) { dots.hide(i); return; }
        const [x, y, z] = w.p;
        p.set((x * Math.cos(sp) + z * Math.sin(sp)) * 9.5, y * 8, (z * Math.cos(sp) - x * Math.sin(sp)) * 9.5).multiplyScalar(lerp(0.6, 1, on));
        p.x += CLOUD_X;
        const g = data.groups.indexOf(w.g), mine = Math.max(0, 1 - Math.abs(g - ch.group)), size = 0.28 * on * (1 + 0.35 * ch.lit * mine);
        dots.put(i, p, IDENTITY, size, size, size, c.set(tokenHues[g]), ch.lit * (1 - mine) * 0.85);
      });
      dots.commit();
      groupTags.forEach((t, g) => {
        const own = data.words.filter((w) => w.g === data.groups[g]), mine = Math.max(0, 1 - Math.abs(g - ch.group));
        const turned = own.map(({ p: [x, y, z] }) => [(x * Math.cos(sp) + z * Math.sin(sp)) * 9.5, y * 8, (z * Math.cos(sp) - x * Math.sin(sp)) * 9.5]);
        const along = (k: number) => turned.map((v) => v[k]), mean = (k: number) => along(k).reduce((s, v) => s + v, 0) / own.length;
        // Animals sit left of their cluster and countries above theirs, so that neither name crosses other dots.
        const side = data.groups[g] === 'animals' ? 'right' : data.groups[g] === 'countries' ? 'center' : 'left';
        const x = side === 'right' ? Math.min(...along(0)) - 0.7 : side === 'center' ? mean(0) : Math.max(...along(0)) + 1.1;
        t.place(p.set(CLOUD_X + x, side === 'center' ? Math.max(...along(1)) + 1.1 : mean(1), mean(2)), atCloud ? lerp(1, mine, ch.lit) * shown(ch.cloud) : 0, camera, side);
      });

      // --- Neighbours of robot --------------------------------------------------------------------
      const atNear = looking(NEAR_X);
      data.nearest.forEach((t, i) => {
        const on = atNear ? stagger(ch.near, i, data.nearest.length) : 0, x = NEAR_X + (i - 3.5) * 2.35, h = t.cos * 7.5 * on;
        if (on < 0.002) nearBars.hide(i);
        else {
          nearBars.put(i, p.set(x, h / 2, 0), IDENTITY, 1.5, Math.max(0.03, h), 1.5, hue.x, 0, 0.35 + 0.5 * t.cos);
          nearBars.label(i, fmt(t.cos), q.set(x, h + valueLift(camera, 1.5) + 0.05, 0), camera.quaternion, 0, on, 1.9);
        }
        nearTags[i].place(q.set(x + 0.5, -0.55, 0.8), on, camera, 'right', 28);
      });
      nearBars.commit();

      // --- Order -----------------------------------------------------------------------------------
      const atOrder = looking(ORDER_X), swapped = ch.posOn > 0.5, flip = Math.abs(Math.cos(Math.PI * ch.posOn));
      sides.forEach((s, side) => {
        const y = side ? -2.3 : 4.4, outY = y - 2.7;
        s.forEach((w, i) => {
          const k = side * 4 + i, on = atOrder ? stagger(ch.order * 2, i, 4) : 0, x = ORDER_X - 3 + i * 4;
          if (on < 0.002) { said.hide(k); flows.hide(k); return; }
          said.put(k, p.set(x, y, 0), IDENTITY, 3.4 * on, 1.2 * on, 0.5 * on, i === 3 ? c.copy(hue.mute) : c.set(tokenHues[[1, 4, 3][side && i < 3 ? 2 - i : i]]), 0, 0.55);
          said.label(k, w.trim(), p, IDENTITY, 0.27, shown(on), 4.4);
          flows.line(k, a.clone().set(x, y - 0.62, 0), q.clone().set(ORDER_X + 3 + (i - 1.5) * 1.2, outY + 0.65, 0), 0.07, hue.s, smooth(ch.order * 2.6 - 1.1), 0.25);
        });
        for (let i = 0; i < OUT; i++) {
          const k = side * OUT + i, on = atOrder ? stagger(Math.max(0, ch.order * 2 - 1), i, OUT, 0.6) : 0;
          if (on < 0.002) { outs.hide(k); continue; }
          const v = (swapped ? data.order.with : data.order.without)[side ? 'b' : 'a'][i];
          outs.put(k, p.set(ORDER_X - 3.4 + i * 1.17, outY, 0), IDENTITY, 1.07 * on, 1.07 * on * flip, 0.35 * on, valueColor(hue.z, v, outMax, c));
          outs.label(k, fmt(v), p, IDENTITY, 0.19, flip < 0.25 ? 0 : shown(on), 1.02, v / outMax > 0.45);
        }
      });
      said.commit(); flows.commit(); outs.commit();
      const told = atOrder ? smooth(ch.order * 5 - 4) : 0;
      again.place(p.set(ORDER_X - 4.4, 1.7, 0), told, camera, 'right');
      changes.forEach((t, i) => t.place(p.set(ORDER_X - 4.4, 0.2, 0), told * (swapped === Boolean(i) ? flip : 0), camera, 'right'));

      // --- Adding positions ---------------------------------------------------------------------------
      const atAdd = looking(ADD_X), join = smooth(ch.add), done = smooth(ch.add * 4 - 3);
      for (let t = 0; t < T; t++) {
        const y = ((T - 1) / 2 - t) * 0.76;
        for (let i = 0; i < C; i++) {
          const k = t * C + i, s = atAdd ? stagger(ch.show, k, T * C, 0.6) : 0, x = ADD_X - 8 + i * 0.86;
          if (s < 0.002) { upper.hide(k); lower.hide(k); continue; }
          valueColor(hue.x, data.wte[t][i], eMax, c);
          if (done > 0) c.lerp(valueColor(hue.x, sum[t][i], sMax, new THREE.Color()), done);
          upper.put(k, p.set(x, lerp(3.4, 0.2, join) + y, 0), IDENTITY, 0.78 * s, 0.69 * s, 0.4 * s, c);
          if (done > 0.995) lower.hide(k);
          else lower.put(k, p.set(x, lerp(-3, 0.2, join) + y, lerp(0, 0.5, join) - 0.6 * done), IDENTITY, 0.78 * s * (1 - done), 0.69 * s * (1 - done), 0.4 * s * (1 - done), valueColor(hue.p, data.wpe[t][i], pMax, c));
        }
        const on = atAdd ? stagger(ch.show, t, T, 0.6) : 0;
        upperNames[t].place(p.set(ADD_X - 8.8, lerp(3.4, 0.2, join) + y, 0), on, camera, 'right');
        lowerNames[t].place(p.set(ADD_X - 8.8, -3 + y, 0), on * (1 - smooth(ch.add * 4)), camera, 'right');
      }
      upper.commit(); lower.commit();
      plus.place(p.set(ADD_X + 2, 0.2, 0.4), atAdd ? smooth(ch.show * 3 - 2) * (1 - smooth(ch.add * 5)) : 0, camera);

      // --- The learned path ------------------------------------------------------------------------------
      const atPath = looking(PATH_X), ps = lerp(-0.6, 0.7, ch.pathSpin), pathCos = Math.cos(ps), pathSin = Math.sin(ps);
      const spot = (i: number, o: THREE.Vector3) => {
        const [x, y, z] = data.positions[Math.min(N - 1, i)];
        return o.set(PATH_X + (x * pathCos + z * pathSin) * 7.5, y * 7, (z * pathCos - x * pathSin) * 7.5);
      };
      for (let i = 0; i < N; i++) {
        const on = atPath && i < N - 1 ? smooth((ch.path * N - i) / 1.5) : 0;
        if (on < 0.01) { thread.hide(i); continue; }
        thread.line(i, spot(i, p.clone()), spot(i + 1, q.clone()), 0.17, c.copy(hue.p), on, 0, lerp(0.25, 1.15, i / N));
      }
      thread.commit();
      stops.forEach((s, k) => {
        const on = atPath ? smooth((ch.path * N - s.i) / 6 + (k === 4 ? 0.5 : 0)) : 0;
        spot(s.i, p);
        if (on < 0.01) beads.hide(k); else beads.put(k, p, IDENTITY, 0.42 * on, 0.42 * on, 0.42 * on, hue.x);
        q.copy(p).addScaledVector(a.set(p.x - PATH_X, p.y, p.z).normalize(), 1.35);
        if (k === 3) q.add(a.set(-0.4, 2.6, 0)); // 768 passes right under 256
        s.tag.place(q, on, camera);
      });
      beads.commit();

      // --- Turning arrows -----------------------------------------------------------------------------------
      const atTurn = looking(TURN_X);
      small.forEach((d, m) => {
        const on = atTurn ? stagger(ch.turnIn, m, 6) : 0, x = TURN_X + (m - 2.5) * 4.1, angle = Q0 - Math.PI / 6;
        d.visible = on > 0.002;
        d.scale.set(1.75 * on, 1.75 * on, on);
        d.position.set(x, 0.6, 0);
        arrow(m, x, 0.6, 0.2, 1.6 * on, angle, hue.q, 0.72, 0.1);
        arrow(6 + m, x, 0.6, 0.32, 1.6 * on, angle + m * THETA * ch.turn, hue.q, 0, 0.14);
        turnNames[m].place(p.set(x, -1.95, 0), on, camera);
        turnPos[m].place(p.set(x, -2.8, 0), on, camera);
      });

      // --- One query, one key --------------------------------------------------------------------------------
      const pairOn = looking(PAIR_X) ? smooth(ch.pair) : 0, qa = Q0 + ch.m * THETA, ka = K0 + ch.n * THETA;
      big.visible = pairOn > 0.002;
      big.scale.set(4.6 * pairOn, 4.6 * pairOn, 2);
      big.position.set(PAIR_X, 0, 0);
      arrow(12, PAIR_X, 0, 0.45, 4.2 * pairOn, qa, hue.q, 0, 0.24);
      arrow(13, PAIR_X, 0, 0.5, 4.2 * pairOn, ka, hue.k, 0, 0.24);
      for (let i = 14; i < 24; i++) { arrows.hide(i); heads.setMatrixAt(i, m4.makeScale(0, 0, 0)); }
      arrows.commit();
      heads.instanceMatrix.needsUpdate = heads.instanceColor!.needsUpdate = true;
      if (pairOn > 0) {
        const m = Math.round(ch.m), n = Math.round(ch.n);
        pairTags[0].set([{ text: 'query at position ', color: theme.q }, { text: `${m}`, color: theme.q, font: fonts.mono }]);
        pairTags[1].set([{ text: 'key at position ', color: theme.k }, { text: `${n}`, color: theme.k, font: fonts.mono }]);
        pairTags[2].set([{ text: 'distance ', color: theme.mute }, { text: `${m - n}`.replace('-', '−'), font: fonts.mono }]);
        pairTags[3].set([{ text: 'score ', color: theme.mute }, { text: fmt(Math.cos(Q0 + m * THETA - (K0 + n * THETA))), color: theme.s, font: fonts.mono }]);
      }
      pairTags.forEach((t, i) => t.place(p.set(PAIR_X + 5.8, 2.6 - i * 1.6 - (i > 1 ? 0.5 : 0), 0), pairOn, camera, 'left'));

      // --- Speeds ----------------------------------------------------------------------------------------------
      const atSpeed = looking(SPEED_X);
      PAIRS.forEach((pair, r) => {
        const on = atSpeed ? stagger(ch.speed, r, PAIRS.length) : 0, y = 4.9 - r * 2.5, R = 0.95, th = ANGLES[pair];
        const tip = (pos: number, o: THREE.Vector3) => o.set(SPEED_X - LEN / 2 + (pos / SPAN) * LEN, y + Math.cos(pos * th) * R, Math.sin(pos * th) * R);
        for (let s = 0; s < SEG; s++) {
          const from = (s / SEG) * SPAN, to = ((s + 1) / SEG) * SPAN, k = r * SEG + s;
          if (on < 0.002 || from >= ch.run) { coils.hide(k); continue; }
          coils.line(k, tip(from, p.clone()), tip(Math.min(to, ch.run) + 0.03, q.clone()), 0.12, hue.q, 1, 0, 0.45 + 0.6 * (0.5 + Math.sin(from * th) / 2));
        }
        if (on < 0.002) hands.hide(r);
        else hands.line(r, p.clone().set(SPEED_X - LEN / 2 + (ch.run / SPAN) * LEN, y, 0), tip(ch.run, q.clone()), 0.2, hue.x, on);
        pairNames[r].place(p.set(SPEED_X - LEN / 2 - 1, y, 0), on, camera, 'right');
        periods[r].place(p.set(SPEED_X + LEN / 2 + 1.7, y, 0), on, camera, 'left');
      });
      coils.commit(); hands.commit();
      axis.forEach(({ v, tag }) => tag.place(p.set(SPEED_X - LEN / 2 + (v / SPAN) * LEN, -6.4, 0), atSpeed ? smooth(ch.run / 3 - v / 3 + 0.5) : 0, camera));

      // --- Kernel ----------------------------------------------------------------------------------------------
      const atKernel = looking(KERNEL_X), W = 0.8;
      for (let m = 0; m < GRID; m++) for (let n = 0; n < GRID; n++) {
        const k = m * GRID + n, on = atKernel ? stagger(ch.kernel, m + n, 2 * GRID, 0.6) : 0;
        if (on < 0.002) { field.hide(k); continue; }
        const v = selfScore(m - n, ANGLES), h = Math.max(0.05, (v - 0.55) * 12) * on, dist = Math.abs(m - n);
        const lit = dist === 0 || dist === 8;
        field.put(k, p.set(KERNEL_X + (n - (GRID - 1) / 2) * W, h / 2 - 3, (m - (GRID - 1) / 2) * W), IDENTITY, W * 0.92, h, W * 0.92, valueColor(hue.s, v - 0.55, 0.45, c, false), lit ? 0 : ch.band * 0.55, lit ? 1 + ch.band * 0.3 : 1);
      }
      field.commit();
      const half = (GRID / 2) * W, labelled = atKernel ? smooth(ch.kernel * 3 - 2) : 0;
      fieldNames[0].place(p.set(KERNEL_X + half + 3, -3.4, 1), labelled, camera, 'left');
      fieldNames[1].place(p.set(KERNEL_X + 7, -3.8, half + 2), labelled, camera, 'right');
      fieldNames[2].place(p.set(KERNEL_X - half - 0.6, 3.4, -half), ch.band * labelled, camera, 'center');
      fieldNames[3].place(p.set(KERNEL_X - half - 0.6, 0.9, 8 * W - half), ch.band * labelled, camera, 'right');
    };
  },
};
