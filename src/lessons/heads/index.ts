import * as THREE from 'three';
import type { Lesson } from '../../engine/lesson.ts';
import type { Shot } from '../../engine/timeline.ts';
import { kinds } from '../../math/heads.ts';
import { fmt, Tag } from '../../engine/text.ts';
import { theme } from '../../engine/theme.ts';
import { lerp, smooth, stagger } from '../../engine/timeline.ts';
import { Cells, IDENTITY, valueLift } from '../../objects/Cells.ts';
import { TokenLabels } from '../../objects/Mat.ts';
import { loadData } from '../data.ts';

/** Written by tools/export_gpt2.py from the real model. */
interface Gpt2 { prompt: string; tokens: string[]; layers: number; heads: number; attention: number[][][][]; next: Array<{ token: string; p: number }>; without?: Record<string, any> }

const CARD = 5.6;            // distance between cards on the wall
const FRONT_Z = 26;          // where a head is held up for a closer look
const LAYER = 5;
const SLAB = 1.1;
const NEXT_X = 60;

/** The heads that are held up, each by its own channel. `two` marks the second sentence. */
const HELD = {
  self: { l: 0, h: 3, two: false }, prev: { l: 4, h: 11, two: false }, ind: { l: 5, h: 5, two: false },
  neg: { l: 10, h: 7, two: true }, mov: { l: 9, h: 9, two: true },
} as const;
type Held = keyof typeof HELD;
const HELD_KEYS = Object.keys(HELD) as Held[];

const WALL: Shot = { x: -13, y: 4.5, z: 0, r: 192, az: -12, el: 5 };
const GRID: Shot = { x: 0, y: 0.2, z: 0, r: 52, az: -14, el: 9 };
const CLOSE: Shot = { x: -3.4, y: 0, z: FRONT_Z, r: 28.5, az: -16, el: 11 };
const BARS: Shot = { x: NEXT_X - 1, y: 2.4, z: 0, r: 34, az: -14, el: 10 };
const SLABS: Shot = { x: 0, y: 0, z: 0, r: 40, az: -16, el: 10 };

/** Put one head away and hold up another. */
const swap = (from: Held, to: Held) => [{ ch: from, to: 0, dur: 1.2 }, { ch: to, to: 1, at: 1.2, dur: 1.8 }, { ch: 'mark', to: 0, dur: 0.6 }];

export const heads: Lesson = {
  id: 'heads',
  title: 'Many heads, in the real GPT-2',
  summary: 'How 768 dimensions become 12 heads, what all 144 heads look at, three jobs we can name, and why looking is not doing.',
  channels: {
    slab: 0, split: 0, fan: 0, layer: 0, wall: 0, sink: 0, many: 0, back: 0, kinds: 0, away: 0, join: 0,
    self: 0, prev: 0, ind: 0, neg: 0, mov: 0, row: 0, mark: 0, ablate: 0, mary: 0, next: 0, guess: 0, diag: 0, solo: 0,
  },
  firstShot: SLABS,
  steps: [
    {
      id: 'why', title: 'One pattern is not enough',
      notes: 'One attention pattern gives each token one row of weights, adding up to one. But a word often needs several things at once: the word just before it, the subject, an earlier copy of itself. One row would blur them all together. So we run attention several times side by side. This amber block is Q for our sentence: fourteen tokens, 768 numbers each. Each copy is free to look for something different.',
      moves: [{ ch: 'slab', to: 1, at: 1, dur: 2.4 }, { ch: 'split', to: 0.3, at: 19, dur: 9 }],
    },
    {
      id: 'split', title: 'Split 768 dimensions into 12 heads', formula: 'heads.split',
      notes: 'GPT-2 does not make twelve full copies. It cuts the 768 numbers into twelve slices of 64. In code it is a reshape and a transpose. Keys and values are cut the same way. Each slice is now a small attention of its own, and all twelve run at once. Nothing is learned in the cut itself. The learning sits in the matrices before it.',
      shot: { ...SLABS, r: 50 }, shotDur: 4,
      moves: [{ ch: 'split', to: 1, at: 6, dur: 3 }, { ch: 'fan', to: 1, at: 19, dur: 3 }],
    },
    {
      id: 'cost', title: 'What twelve heads cost',
      detail: { at: 8, runs: [{ text: '2,362,368 attention parameters per block', weight: 600 }] },
      notes: 'What does this cost? Almost nothing extra, because twelve times 64 is still 768. In one block, attention has about 2.4 million parameters, and over twelve blocks about 28 million, a little under a quarter of the model. We get twelve views for the price of one. Each view is just narrower.',
      moves: [{ ch: 'fan', to: 0, at: 1, dur: 2.5 }, { ch: 'split', to: 0, at: 6, dur: 2.5 }, { ch: 'split', to: 1, at: 15, dur: 3 }],
    },
    {
      id: 'read', title: 'How to read one head',
      notes: 'Learn to read one head first. This is head 3 of layer 0. Rows are the tokens that look, columns the tokens looked at. A tall bright block is a large weight. The upper right half is missing: the causal mask, no looking into the future. This head mostly looks at itself, the bright diagonal. Try to predict a row before you read it. That habit will help you with every picture like this one.',
      shot: CLOSE, shotDur: 3,
      moves: [{ ch: 'solo', to: 1, dur: 0.6 }, { ch: 'fan', to: 0, dur: 0.1 }, { ch: 'slab', to: 0, dur: 1.2 }, { ch: 'self', to: 1, at: 1, dur: 2.4 },
        { ch: 'mark', to: 1, at: 7, dur: 1 }, { ch: 'row', to: 13, at: 8, dur: 9, ease: 'linear' }, { ch: 'mark', to: 0, at: 17, dur: 1 }, { ch: 'diag', to: 1, at: 19, dur: 3 }],
    },
    {
      id: 'rows', title: 'One row, one budget',
      notes: 'Read it row by row. Every row adds up to one, so think of it as a budget. The first token can only see itself. The second splits its budget between two places. The last has fourteen to choose from. The label shows where the largest share of each row goes.',
      moves: [{ ch: 'diag', to: 0, dur: 0.8 }, { ch: 'row', to: 0, dur: 0.1 }, { ch: 'mark', to: 1, at: 7, dur: 1 }, { ch: 'row', to: 1, at: 11, dur: 1.2 }, { ch: 'row', to: 13, at: 14, dur: 1.2 }, { ch: 'row', to: 2, at: 17, dur: 7, ease: 'linear' }],
    },
    {
      id: 'each', title: 'Each head has its own pattern', formula: 'heads.each',
      notes: 'Now all twelve heads of layer 5, counting from zero, on the same sentence. Some are sharp, some soft, some have short stripes where the sentence repeats. Nobody assigned these roles. The heads started from random numbers and training pushed them apart. If two heads did exactly the same thing, one of them would be wasted.',
      shot: GRID, shotDur: 3,
      moves: [{ ch: 'solo', to: 0, dur: 0.6 }, { ch: 'self', to: 0, dur: 1.4 }, { ch: 'mark', to: 0, dur: 0.5 }, { ch: 'layer', to: 1, at: 1.4, dur: 3, ease: 'linear' }],
    },
    {
      id: 'sink', title: 'Why is the first column bright?',
      notes: 'In many heads the first column is bright: rows send much of their budget to the first word, The. It is not a bug. A row must add up to one, so a head cannot say: nothing here for me. A common reading is that it parks the spare weight on the first token. This is called an attention sink.',
      shot: { ...GRID, az: -3, el: 14, r: 50 }, shotDur: 26,
      moves: [{ ch: 'sink', to: 1, at: 2, dur: 1.6 }],
    },
    {
      id: 'wall', title: '12 layers × 12 heads',
      notes: 'Zoom out. These are all the heads of GPT-2 small: twelve layers of twelve, 144 patterns for one sentence, layer zero at the bottom. It looks like noise at first, but there are diagonals, columns and stripes, and many appear again on other sentences. Nobody designed any of these.',
      shot: WALL, shotDur: 3.6,
      moves: [{ ch: 'sink', to: 0, dur: 1 }, { ch: 'wall', to: 1, at: 1, dur: 6, ease: 'linear' }],
    },
    {
      id: 'many', title: 'How many heads are parked?',
      notes: 'How common is parking? Keep only the heads that give the first token more than half their weight on average. There are 104 of the 144. That does not make them useless. On a sentence that contains what they look for, a parked head can wake up.',
      moves: [{ ch: 'many', to: 1, at: 3, dur: 3 }],
    },
    {
      id: 'find', title: 'Search for a simple rule',
      notes: 'Can we name a head\'s job? Take a simple rule: look at the token just before you. Measure for every head how much weight goes exactly there, and keep those above one half. Only two pass. Layer 4 head 11 scores almost exactly one. The next scores 0.57. Let us pick up the winner.',
      moves: [{ ch: 'many', to: 0, dur: 1 }, { ch: 'back', to: 1, at: 7, dur: 2.5 }],
    },
    {
      id: 'previous', title: 'Layer 4, head 11: look one token back',
      notes: 'An almost perfect line, one step below the diagonal. Robot looks at small, climbed looks at robot. This is a previous token head. Attention carries information from the token looked at to the token looking. So now the position of robot also says: the word before me was small. Keep that in mind. On its own it looks boring. Its value is in what later layers can do with it.',
      shot: CLOSE, shotDur: 3,
      moves: [{ ch: 'solo', to: 1, dur: 0.8 }, { ch: 'back', to: 0, dur: 1.4 }, { ch: 'prev', to: 1, at: 1, dur: 2.4 }, { ch: 'row', to: 2, dur: 0.1 }, { ch: 'mark', to: 1, at: 4, dur: 1 }, { ch: 'row', to: 3, at: 6.5, dur: 0.8 }, { ch: 'row', to: 13, at: 9, dur: 6, ease: 'linear' }, { ch: 'mark', to: 0, at: 16, dur: 0.6 }, { ch: 'row', to: 2, at: 16.8, dur: 0.1 }, { ch: 'mark', to: 1, at: 17, dur: 0.8 }],
    },
    {
      id: 'repeat', title: 'When the sentence repeats',
      notes: 'The second half of the sentence says: the small robot climbed the old. You know the next word is tower, because you just read it. Does a head do this? Here is layer 5, head 5. Watch small and robot. They do not look at their earlier copy. They look one step to the right of it. Not every row is this clean.',
      moves: [...swap('prev', 'ind'), { ch: 'row', to: 9, dur: 0.1 }, { ch: 'mark', to: 1, at: 16, dur: 1 }, { ch: 'row', to: 10, at: 19, dur: 3 }],
    },
    {
      id: 'induction', title: 'What came next last time?',
      notes: 'Look at the last row. The token old puts 0.91 of its weight on tower, the word that followed old the first time. This is an induction head. It brings back: the word here was tower. It is one of the simplest forms of learning from context, and it works for names and code too. Try it with a made up name: once the model has seen it, it can repeat it.',
      shot: { ...CLOSE, az: -5, el: 8, r: 27 }, shotDur: 24,
      moves: [{ ch: 'row', to: 13, dur: 2 }, { ch: 'mark', to: 1, dur: 0.6 }],
    },
    {
      id: 'circuit', title: 'Two heads working together',
      notes: 'How does it find the place? The previous token head already wrote, at the position of tower: the word before me was old. The last token, old, builds a query that asks for exactly that. The key at tower matches, and its value comes back. Together they do what one attention layer cannot. That is a circuit.',
      // First what the lower head wrote at “tower”, then what the upper head asks from the last token.
      moves: [...swap('ind', 'prev'), { ch: 'row', to: 6, at: 1.2, dur: 0.1 }, { ch: 'mark', to: 1, at: 3, dur: 1 },
        { ch: 'mark', to: 0, at: 11, dur: 0.6 }, { ch: 'prev', to: 0, at: 11, dur: 1.2 }, { ch: 'ind', to: 1, at: 12.2, dur: 1.8 }, { ch: 'row', to: 13, at: 12.2, dur: 0.1 }, { ch: 'mark', to: 1, at: 14.5, dur: 1 }],
    },
    {
      id: 'ablate', title: 'Test it: switch one head off',
      notes: 'A nice story needs a test. We switch layer 4 head 11 off by setting its output to zero. The induction score of our head only drops from 0.69 to 0.65, and tower from 96 to 95 percent. So this head helps, but it is not the only path.',
      shot: BARS, shotDur: 3,
      moves: [{ ch: 'ind', to: 0, dur: 1 }, { ch: 'mark', to: 0, dur: 0.5 }, { ch: 'away', to: 1, dur: 1 }, { ch: 'ablate', to: 1, at: 1.2, dur: 2.5, ease: 'linear' }],
    },
    {
      id: 'names', title: 'A second sentence',
      notes: 'A second sentence: when Mary and John went to the store, John gave a drink to. GPT-2 gives Mary 45 percent and John 6. Which head brings the name to the end? Look at every head\'s last row. The winner is layer 10, head 7, with 0.58 of its weight on Mary. So it produces the answer. Does it?',
      shot: CLOSE, shotDur: 3,
      moves: [{ ch: 'ablate', to: 0, dur: 0.8 }, { ch: 'guess', to: 1, at: 1, dur: 2, ease: 'linear' }, { ch: 'guess', to: 0, at: 10, dur: 0.8 }, { ch: 'neg', to: 1, at: 10.5, dur: 2 }, { ch: 'row', to: 13, dur: 0.1 }, { ch: 'mark', to: 1, at: 16, dur: 1.5 }],
    },
    {
      id: 'mover', title: 'Another head that looks at Mary',
      notes: 'A second candidate, layer 9 head 9, looks at Mary less: 0.36. From the pictures you would say the first head matters more. But a pattern only shows where a head looks, not what it does with what it finds. To know that, we have to change the model and watch the output. The value matrix and the output matrix decide that, and neither is visible here.',
      shot: { ...CLOSE, az: -6, r: 27 }, shotDur: 24,
      moves: [...swap('neg', 'mov'), { ch: 'mark', to: 1, at: 4, dur: 1 }],
    },
    {
      id: 'without', title: 'Looking is not doing',
      notes: 'Switch each head off and read Mary again. With the whole model, 45 percent. Without layer 9 head 9 it drops to 41. Without layer 10 head 7, the one that looked most, Mary rises to 68. That head was pushing the answer down. Researchers call these negative name movers. So treat an attention map as a clue, and test it.',
      shot: BARS, shotDur: 3,
      moves: [{ ch: 'mov', to: 0, dur: 1 }, { ch: 'mark', to: 0, dur: 0.5 }, { ch: 'mary', to: 1, at: 1.2, dur: 12, ease: 'linear' }],
    },
    {
      id: 'careful', title: 'Three rules for reading heads',
      notes: 'Take three rules from this. First, an attention map is a clue, not an explanation. Second, to claim that a head causes something, remove it and measure what changes. Third, expect backups: other heads can take over, so a small effect does not prove that a head is unimportant. Reading models this way is called mechanistic interpretability.',
      shot: { ...BARS, az: -2, el: 14 }, shotDur: 24,
      moves: [],
    },
    {
      id: 'concat', title: 'Put the twelve heads back together', formula: 'heads.concat',
      notes: 'Each head returns 64 numbers per token. We place the twelve results side by side and have 768 again. Then one learned matrix, W O, mixes them, so that later layers can use what any head found. That is how our two heads could work together. After mixing, the result is added back into the token\'s stream.',
      shot: SLABS, shotDur: 3,
      moves: [{ ch: 'mary', to: 0, dur: 0.8 }, { ch: 'join', to: 1, at: 1, dur: 2 }, { ch: 'slab', to: 1, at: 1, dur: 1.6 }, { ch: 'split', to: 0, at: 12, dur: 3 }],
    },
    {
      id: 'next', title: 'And the model finishes the sentence',
      notes: 'For our first sentence GPT-2 says tower, with about 96 percent. These are its real top five. It is this sure because the sentence already appeared once. The Mary sentence was harder: its best guess had only 45 percent. Confidence depends on what the context lets the model know.',
      shot: BARS, shotDur: 3,
      moves: [{ ch: 'join', to: 0, dur: 0.8 }, { ch: 'slab', to: 0, dur: 0.8 }, { ch: 'next', to: 1, at: 1, dur: 3, ease: 'linear' }],
    },
    {
      id: 'recap', title: 'What the heads do',
      notes: 'A head is a small attention, 64 wide, twelve to a block. On one sentence, many are parked. A few have jobs we can name: look one back, or find what came next last time. Still lit are the heads with those two patterns, and a pattern is not proof. Next: the MLP, the small violet network, where each token thinks alone.',
      shot: WALL, shotDur: 3.6,
      moves: [{ ch: 'solo', to: 0, at: 0.8, dur: 1 }, { ch: 'next', to: 0, dur: 0.8 }, { ch: 'away', to: 0, at: 0.8, dur: 1.6 }, { ch: 'kinds', to: 1, at: 16, dur: 3 }],
    },
  ],

  async create({ root, camera }) {
    const [data, two] = await Promise.all([loadData<Gpt2>('gpt2-repeat'), loadData<Gpt2>('gpt2-names')]);
    const T = data.tokens.length, P = 4.6 / T;
    const mint = new THREE.Color(theme.s), c = new THREE.Color(), p = new THREE.Vector3(), m4 = new THREE.Matrix4(), size = new THREE.Vector3();
    const shade = (v: number, out: THREE.Color) => out.copy(mint).multiplyScalar(0.03 + 1.0 * v ** 0.75);
    const kind = kinds(data.attention, data.tokens);

    // One draw call per head: 144 cards of T × T blocks. The blocks never move within a card; only their brightness changes.
    const geo = new THREE.BoxGeometry(1, 1, 1);
    const mat = new THREE.MeshStandardMaterial({ roughness: 0.55 });
    const cards = data.attention.flatMap((layer, l) => layer.map((att, h) => {
      const mesh = new THREE.InstancedMesh(geo, mat, (T * (T + 1)) / 2); // the masked half is not drawn
      let n = 0;
      for (let i = 0; i < T; i++) for (let j = 0; j <= i; j++, n++) {
        const v = att[i][j], d = 0.08 + v * 1.1;
        m4.compose(p.set((j - (T - 1) / 2) * P, ((T - 1) / 2 - i) * P, d / 2), IDENTITY, size.set(P * 0.9, P * 0.9, d));
        mesh.setMatrixAt(n, m4);
        mesh.setColorAt(n, shade(v, c));
      }
      mesh.computeBoundingSphere();
      root.add(mesh);
      return { mesh, att, l, h, k: l * 12 + h, painted: '' };
    }));
    const wallAt = (l: number, h: number, o: THREE.Vector3) => o.set((h - 5.5) * CARD, (l - 5.5) * CARD, 0);
    const gridAt = (h: number, o: THREE.Vector3) => o.set(((h % 6) - 2.5) * CARD, h < 6 ? CARD / 2 : -CARD / 2, 0);

    const slabs = new Cells(root, 12);
    const slabName = new Tag(root, [{ text: 'Q', color: theme.q }, { text: `  ${T} × 768`, color: theme.mute, size: 0.65, weight: 500 }], 1.2);
    const sliceName = new Tag(root, [{ text: `12 × (${T} × 64)`, color: theme.mute, weight: 500 }], 0.9);
    const joinName = new Tag(root, [{ text: `${T} × 768`, color: theme.z, weight: 500 }], 0.9);
    const headNames = Array.from({ length: 12 }, (_, h) => new Tag(root, [{ text: `head ${h}`, color: theme.mute, weight: 500 }], 0.62));
    const layerNames = Array.from({ length: 12 }, (_, l) => new Tag(root, [{ text: `layer ${l}`, color: theme.mute, weight: 500 }], 2));

    // The head that is held up, with the words of its sentence.
    const close = new Cells(root, T * T);
    const words = [data, two].map((d) => d.tokens.map((t) => t.trim()));
    const rows = words.map((w) => new TokenLabels(root, w, 0.5)), cols = words.map((w) => new TokenLabels(root, w, 0.5));
    const titles = Object.fromEntries(HELD_KEYS.map((k) => [k, new Tag(root, `layer ${HELD[k].l}, head ${HELD[k].h}`, 0.62)])) as Record<Held, Tag>;
    const bestTag = new Tag(root, ' ', 0.7, true);

    // Three small bar charts at the same spot; only one shows at a time.
    const z = new THREE.Color(theme.z), mute = new THREE.Color(theme.mute), amber = new THREE.Color(theme.q), q = new THREE.Vector3();
    const chart = (title: string, items: Array<{ name: string; value: number; label: string }>, full: number, gap: number, at = NEXT_X, y0 = 0, z0 = 0, beside = 0) => {
      const heading = new Tag(root, [{ text: title, color: theme.mute, weight: 500 }], 0.85);
      const bars = new Cells(root, items.length, { text: true, shadow: true });
      const names = items.map((t) => new Tag(root, t.name, 0.7));
      return (grown: number) => {
        items.forEach((t, i) => {
          const on = stagger(grown, i, items.length), x = at + (i - (items.length - 1) / 2) * gap, h = Math.max(0.05, (t.value / full) * 6.2) * on;
          if (on < 0.002) bars.hide(i);
          else {
            const w = 1.6 * Math.min(1, on * 3); // thins away instead of vanishing
            bars.put(i, q.set(x, y0 + h / 2, z0), IDENTITY, w, h, w, i ? mute : z, 0, 0.9);
            bars.label(i, t.label, q.set(x, y0 + h + valueLift(camera, 1.6), z0), camera.quaternion, 0, on, 2.1);
          }
          names[i].place(q.set(x, y0 - 0.75, z0 + 0.8), on, camera);
        });
        bars.commit();
        heading.place(q.set(at + beside, y0 + (beside ? 4.4 : (Math.max(...items.map((t) => t.value)) / full) * 6.2 + 1.9), z0), smooth(grown * 3), camera);
      };
    };
    const percent = (p: number) => `${fmt(p * 100, 0)}%`;
    const [whole, cut] = data.without!.L4H11.induction as [number, number];
    const ablate = chart('induction score of layer 5, head 5', [{ name: 'whole model', value: whole, label: fmt(whole) }, { name: 'without L4H11', value: cut, label: fmt(cut) }], 1, 5);
    const mary = chart('probability of “Mary”', [
      { name: 'whole model', value: two.next[0].p, label: percent(two.next[0].p) },
      { name: 'without L9H9', value: two.without!.L9H9, label: percent(two.without!.L9H9) },
      { name: 'without L10H7', value: two.without!.L10H7, label: percent(two.without!.L10H7) },
    ], 1, 5.4);
    const predictions = chart('next word', data.next.slice(0, 5).map((t) => ({ name: t.token.trim(), value: t.p, label: `${fmt(t.p * 100, 1)}%` })), 1, 3.1, NEXT_X, 0, 0, 3.1);

    // Shown where the second sentence's cards will appear.
    const guess = chart('next word', two.next.slice(0, 4).map((t) => ({ name: t.token.trim(), value: t.p, label: percent(t.p) })), 1, 3.1, -0.6, -4, FRONT_Z);

    return (ch) => {
      // --- 768 dimensions cut into 12, and put back ------------------------------------------------
      const join = smooth(ch.join);
      for (let h = 0; h < 12; h++) {
        const fan = stagger(ch.fan, h, 12, 0.35) * (1 - join), gone = smooth(stagger(ch.layer, h, 12, 0.5) * 2) * (1 - join);
        const on = smooth(ch.slab) * (1 - gone);
        q.set((h - 5.5) * (SLAB + 0.5 * smooth(ch.split)), 0, 0).lerp(gridAt(h, p), fan);
        slabs.put(h, q, IDENTITY, (SLAB - 0.03 * (1 - ch.split)) * on, 6.4 * lerp(1, 0.7, fan) * on, 0.7 * on, c.copy(amber).lerp(z, join), h % 2 ? 0.12 * smooth(ch.split) : 0, 0.8);
      }
      slabs.commit();
      slabName.place(q.set(0, 4.2, 0), smooth(ch.slab) * (1 - smooth((ch.split - 0.35) * 3)) * (1 - join), camera);
      sliceName.place(q.set(0, 4.2, 0), smooth(ch.slab) * smooth(ch.split * 2 - 1) * (1 - smooth(ch.fan * 4)) * (1 - join), camera);
      joinName.place(q.set(0, 4.2, 0), join * (1 - smooth(ch.split * 2)), camera);

      // --- The cards ---------------------------------------------------------------------------
      const held = Math.max(...HELD_KEYS.map((k) => ch[k]));
      const wall = smooth(ch.wall * 2.5), there = (1 - smooth(ch.away)) * (1 - smooth(ch.join * 2)) * (1 - smooth(ch.solo));
      const usePrev = HELD_KEYS.reduce((a, b) => (ch[b] > ch[a] ? b : a));
      for (const card of cards) {
        const { mesh, att, l, h, k } = card;
        const grow = (l === LAYER ? stagger(ch.layer, h, 12, 0.5) : stagger(Math.max(0, ch.wall * 1.5 - 0.5), Math.abs(l - LAYER) * 12 + h, 84 + 12, 0.7)) * there;
        const taken = held > 0.001 && !HELD[usePrev].two && HELD[usePrev].l === l && HELD[usePrev].h === h;
        mesh.visible = grow > 0.002 && !taken;
        if (!mesh.visible) continue;
        wallAt(l, h, mesh.position);
        if (l === LAYER && wall < 1) mesh.position.lerp(gridAt(h, p), 1 - wall);
        mesh.scale.setScalar(grow);
        // Brightness: the whole card for "which heads", the first column for the sink.
        const keep = lerp(1, kind.first[k] > 0.5 ? 1 : 0.1, ch.many)
          * lerp(1, kind.previous[k] > 0.5 ? 1 : 0.1, ch.back) * lerp(1, kind.previous[k] > 0.5 || kind.induction[k] > 0.5 ? 1 : 0.1, ch.kinds);
        const paint = `${keep.toFixed(3)} ${ch.sink.toFixed(3)}`;
        if (paint === card.painted) continue;
        card.painted = paint;
        for (let i = 0, n = 0; i < T; i++) for (let j = 0; j <= i; j++, n++) mesh.setColorAt(n, shade(att[i][j], c).multiplyScalar(keep * (j ? 1 - 0.85 * ch.sink : 1)));
        mesh.instanceColor!.needsUpdate = true;
      }
      headNames.forEach((t, h) => { gridAt(h, q); q.y += CARD / 2 - 0.1; t.place(q, smooth(ch.layer * 3 - 2) * (1 - smooth(ch.wall * 5)) * there, camera); });
      layerNames.forEach((t, l) => { wallAt(l, 0, q); q.x -= CARD * 0.65; t.place(q, smooth(ch.wall * 4 - 3) * there, camera, 'right'); });

      // --- One head held up ----------------------------------------------------------------------
      const who = HELD[usePrev], near = smooth(held), set = who.two ? 1 : 0;
      const att = (who.two ? two : data).attention[who.l][who.h];
      const scale = lerp(1, 1.62, near), cell = P * scale;
      if (who.two) p.set(-0.6, 0.1, FRONT_Z); else wallAt(who.l, who.h, p).lerp(q.set(-0.6, 0.1, FRONT_Z), near);
      const cx = p.x, cy = p.y, cz = p.z, grown = who.two ? near : 1;
      const row = Math.round(ch.row), mark = ch.mark * smooth(near * 4 - 3);
      for (let i = 0; i < T; i++) for (let j = 0; j < T; j++) {
        const n = i * T + j;
        if (held < 0.001 || j > i) { close.hide(n); continue; }
        const v = att[i][j], d = (0.08 + v * 1.1) * scale;
        q.set(cx + (j - (T - 1) / 2) * cell, cy + ((T - 1) / 2 - i) * cell, cz + d / 2);
        const lit = Math.max(0, 1 - Math.abs(i - ch.row));
        close.put(n, q, IDENTITY, cell * 0.92 * grown, cell * 0.92 * grown, d * grown, shade(v, c), Math.max(mark * (1 - lit) * 0.75, i === j ? 0 : ch.diag * 0.8), 1);
      }
      close.commit();
      const labels = smooth(near * 4 - 3), edge = (T / 2) * cell;
      const best = att[row].indexOf(Math.max(...att[row]));
      [0, 1].forEach((s) => {
        const on = s === set ? labels : 0;
        rows[s].update((i, o) => o.set(cx - edge - 0.25, cy + ((T - 1) / 2 - i) * cell, cz), on, camera, 'right', (i) => (i === row ? 1 : 1 - mark * 0.7));
        cols[s].update((j, o) => o.set(cx + (j - (T - 1) / 2) * cell + 0.12, cy - edge - 0.66, cz), on, camera, 'right', (j) => (j === best ? 1 : 1 - mark * 0.7), 48);
      });
      HELD_KEYS.forEach((k) => titles[k].place(q.set(cx + 0.6, cy + edge - 0.2, cz + 1), k === usePrev ? labels : 0, camera, 'left'));
      bestTag.set([{ text: `${words[set][row]} → ${words[set][best]}  ${fmt(att[row][best])}` }]);
      bestTag.place(q.set(cx + 0.9, cy + edge * 0.5, cz + 1), mark, camera, 'left');

      // --- The three charts ----------------------------------------------------------------------
      ablate(ch.ablate);
      mary(ch.mary);
      guess(ch.guess);
      predictions(ch.next);
    };
  },
};
