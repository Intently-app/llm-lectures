import * as THREE from 'three';
import type { Lesson } from '../../engine/lesson.ts';
import { Tag } from '../../engine/text.ts';
import { fonts, theme, tokenHues } from '../../engine/theme.ts';
import { lerp, smooth, stagger } from '../../engine/timeline.ts';
import { corpus, train } from '../../math/bpe.ts';
import { Cells, IDENTITY, valueLift } from '../../objects/Cells.ts';
import { loadData } from '../data.ts';

/** Written by tools/export_series.py from GPT-2's own tokenizer. */
interface TokenData {
  vocab: number;
  word: { word: string; steps: Array<{ at: number; a: string; b: string; rank: number }>; tokens: string[]; ids: number[] };
  sentence: Array<{ text: string; id: number }>;
  examples: Array<{ text: string; tokens: string[]; ids: number[] }>;
  languages: Array<{ name: string; text: string; chars: number; tokens: number }>;
}

/** Spaces belong to tokens, so they must be visible. */
const show = (s: string) => s.replaceAll(' ', '·');
const MERGES = 11, ROUNDS = 4;
// Each part of the lecture has its own place in the scene.
const LEARN_X = 60, WALL_X = 140, SPACE_X = 220, LANG_X = 280;
const PITCH = 1.22, LEVEL = 1.75;
const rounds = train(corpus, ROUNDS);

export const tokensLesson: Lesson = {
  id: 'tokens',
  title: 'From text to tokens',
  summary: 'Bytes, merges, where the merge list comes from, the vocabulary, and what tokens cost.',
  channels: { text: 0, bytes: 0, merge: 0, pick: 0, corpus: 0, round: 0, wall: 0, light: 0, rows: 0, lang: 0 },
  firstShot: { x: 0, y: 0.4, z: 0, r: 23, az: -10, el: 8 },
  steps: [
    {
      id: 'text', title: 'A model only reads numbers', formula: 'tok.map',
      notes: 'Text has to become a list of whole numbers before anything else can happen. We follow one word, "tokenization", with the space in front of it. The dot marks that space: in GPT-2 it is part of the word.',
      moves: [{ ch: 'text', to: 1, at: 0.2, dur: 2, ease: 'linear' }],
    },
    {
      id: 'bytes', title: 'Start from bytes', formula: 'tok.bytes',
      notes: 'Every text on a computer is already bytes, and there are only 256 of them. So this always works, for any language or emoji. But 13 numbers for one word is wasteful: attention cost grows with the square of the length.',
      moves: [{ ch: 'bytes', to: 1, at: 0.2, dur: 1.8, ease: 'linear' }],
    },
    {
      id: 'merge', title: 'Merge pairs, in a fixed order', formula: 'tok.vocab',
      notes: 'GPT-2 carries a list of 50,000 merges. We apply the ones that fit, lowest number first. Number 1 is space plus t. "o n" is number 6, "at" is number 10, and "·token" needs number 10,986, so it comes last. A merge never crosses from one word to the next.',
      shot: { x: -2.6, y: 3.7, z: 0, r: 32, az: -12, el: 7 },
      moves: [{ ch: 'bytes', to: 0, at: 0, dur: 0.7, ease: 'linear' }, { ch: 'merge', to: MERGES, at: 1, dur: 9, ease: 'linear' }],
      hold: 2,
    },
    {
      id: 'pick', title: 'Two tokens are left', formula: 'tok.vocab',
      notes: 'No rule joins these two, so we stop. Thirteen bytes became two tokens, and each has a fixed number. The model never sees the letters. That is why it can struggle with spelling or with counting letters.',
      moves: [{ ch: 'pick', to: 1, at: 0.2, dur: 1.2 }],
      hold: 2,
    },
    {
      id: 'corpus', title: 'Where do the merges come from?', formula: 'tok.train',
      notes: 'They are learned once, before the model is trained, by counting. This tiny corpus is the example from the paper that introduced the method for language: four words, with how often each occurs. The bars count neighbouring pairs.',
      shot: { x: LEARN_X + 0.6, y: 0.2, z: 0, r: 29, az: -12, el: 8 }, shotDur: 2.6,
      moves: [{ ch: 'corpus', to: 1, at: 1.4, dur: 2.2, ease: 'linear' }],
    },
    {
      id: 'learn', title: 'Count, merge, repeat', formula: 'tok.train',
      notes: 'Two pairs lead with nine each: e-s and s-t. We take the first, e-s: 6 times in "newest", 3 in "widest". It becomes one symbol, and we count again. After four rounds we have "est" and "low": useful pieces, found by counting alone. GPT-2 did this 50,000 times.',
      moves: Array.from({ length: ROUNDS }, (_, i) => ({ ch: 'round', to: i + 1, at: 0.8 + i * 2.6, dur: 1.5 })),
      hold: 2,
    },
    {
      id: 'vocabulary', title: 'The vocabulary',
      notes: 'All 50,257 tokens, one tile each, in the order of their numbers. Common pieces were merged early, so they sit near the top. "the" is 262; "climbed" is 19,952. From here on the sentence is these seven numbers.',
      shot: { x: WALL_X - 5, y: 0.6, z: 0, r: 53, az: -16, el: 7 }, shotDur: 2.8,
      moves: [{ ch: 'wall', to: 1, at: 1, dur: 2.2, ease: 'linear' }, { ch: 'light', to: 1, at: 3.4, dur: 4, ease: 'linear' }],
      hold: 2,
    },
    {
      id: 'spaces', title: 'Small changes, different tokens',
      notes: 'With a space in front, "robot" is one token. Without it, it is two. A capital letter changes it again. Numbers are cut in places that mean nothing, which is one reason arithmetic is hard for these models.',
      shot: { x: SPACE_X - 1.6, y: 0.3, z: 0, r: 26, az: -12, el: 7 }, shotDur: 2.6,
      moves: [{ ch: 'rows', to: 1, at: 1.6, dur: 3, ease: 'linear' }],
      hold: 2,
    },
    {
      id: 'languages', title: 'Not every language pays the same',
      notes: 'The same sentence: 6 tokens in English, 12 in German, 35 in Hindi, because GPT-2\'s merges were counted on mostly English text. More tokens means more cost and less room in the context. Newer tokenizers with larger vocabularies narrow this gap.',
      shot: { x: LANG_X - 1.6, y: 2.5, z: 0, r: 31, az: -14, el: 10 }, shotDur: 2.6,
      moves: [{ ch: 'lang', to: 1, at: 1.6, dur: 2.6, ease: 'linear' }],
      hold: 2,
    },
  ],

  async create({ root, camera }) {
    const data = await loadData<TokenData>('tokens');
    const letters = [...data.word.word], L = letters.length;
    const white = new THREE.Color(theme.x), violet = new THREE.Color(theme.w), amber = new THREE.Color(theme.q), mute = new THREE.Color('#5d6676'), lime = new THREE.Color(theme.z);
    const p = new THREE.Vector3(), q = new THREE.Vector3(), c = new THREE.Color();

    // --- One word: letters at the bottom, every merge a wider block above the two it joins. -----------
    interface Node { text: string; from: number; to: number; level: number; rank: number; kids: number[] }
    const nodes: Node[] = letters.map((text, i) => ({ text, from: i, to: i, level: 0, rank: 0, kids: [] }));
    const live = nodes.map((_, i) => i);
    for (const s of data.word.steps) {
      const a = live[s.at], b = live[s.at + 1];
      nodes.push({ text: s.a + s.b, from: nodes[a].from, to: nodes[b].to, level: Math.max(nodes[a].level, nodes[b].level) + 1, rank: s.rank, kids: [a, b] });
      live.splice(s.at, 2, nodes.length - 1);
    }
    const finals = new Set(live);
    const blocks = new Cells(root, nodes.length, { text: true, slot: 900 });
    const byteCells = new Cells(root, L, { text: true });
    const links = new Cells(root, nodes.length * 2, { plain: true });
    const ranks = nodes.map((n) => (n.rank ? new Tag(root, [{ text: `#${n.rank.toLocaleString('en-US')}`, color: theme.mute, weight: 500, font: fonts.mono }], 0.5) : null));
    const ids = live.map((_, i) => new Tag(root, [{ text: String(data.word.ids[i]), color: theme.z, font: fonts.mono }], 1));
    const nx = (n: Node) => ((n.from + n.to) / 2 - (L - 1) / 2) * PITCH;
    const ny = (n: Node) => n.level * LEVEL;

    // --- Learning merges ------------------------------------------------------------------------------
    const spots = corpus.flatMap((w, r) => [...w.text].map((ch, i) => ({ r, i, ch })));
    const chars = new Cells(root, spots.length, { text: true });
    const counts = corpus.map((w) => new Tag(root, [{ text: `${w.count} ×`, color: theme.mute, weight: 500 }], 0.8));
    const SLOTS = 7;
    const pairBars = new Cells(root, SLOTS, { text: true, shadow: true });
    const pairNames = Array.from({ length: SLOTS }, () => new Tag(root, ' ', 0.66));
    const groupOf = (word: string[], i: number) => { let n = 0; for (let g = 0; g < word.length; g++) { n += word[g].length; if (i < n) return g; } return 0; };

    // --- Vocabulary wall ------------------------------------------------------------------------------
    const COLS = 288, ROWS = Math.ceil(data.vocab / COLS), TILE = 0.105;
    const wall = new THREE.InstancedMesh(new THREE.BoxGeometry(TILE * 0.82, TILE * 0.82, 0.08), new THREE.MeshStandardMaterial({ roughness: 0.6 }), data.vocab);
    const m4 = new THREE.Matrix4();
    const tileAt = (id: number, o: THREE.Vector3) => o.set(WALL_X + 3.5 + ((id % COLS) - COLS / 2) * TILE, (ROWS / 2 - Math.floor(id / COLS)) * TILE, 0);
    let seed = 11;
    for (let i = 0; i < data.vocab; i++) {
      seed = (seed * 16807) % 2147483647;
      wall.setMatrixAt(i, m4.setPosition(tileAt(i, p)));
      wall.setColorAt(i, c.copy(violet).multiplyScalar(0.16 + 0.2 * (seed / 2147483647)));
    }
    wall.computeBoundingSphere();
    root.add(wall);
    const words = new Cells(root, data.sentence.length, { text: true, slot: 560 });
    const wordIds = new Cells(root, data.sentence.length, { text: true });
    const marks = new Cells(root, data.sentence.length * 2, { plain: true });

    // --- Rows of examples -----------------------------------------------------------------------------
    const examples = [0, 1, 2, 3, 4, 5].map((i) => data.examples[i]);
    const cells = examples.flatMap((e, r) => e.tokens.map((t, i) => ({ r, t, id: e.ids[i], x: e.tokens.slice(0, i).reduce((s, u) => s + width(u), 0), w: width(t) })));
    const pieces = new Cells(root, cells.length, { text: true, slot: 640 });
    const typed = examples.map((e) => new Tag(root, [{ text: `“${e.text}”`, weight: 500, font: fonts.mono }], 0.72));

    const langBars = new Cells(root, data.languages.length, { text: true, shadow: true });
    const langNames = data.languages.map((l) => new Tag(root, l.name, 0.85));
    const langText = data.languages.map((l) => new Tag(root, [{ text: l.text, color: theme.mute, weight: 500 }], 0.6));

    return (ch) => {
      const looking = (x: number) => Math.abs(ch['cam.x'] - x) < 34; // the parts are far apart: draw only the near one
      // --- One word ----------------------------------------------------------------------------
      const here = looking(0), done = Math.floor(ch.merge + 1e-6);
      nodes.forEach((n, i) => {
        const m = i - L, on = here ? (m < 0 ? stagger(ch.text, i, L) : smooth((ch.merge - m) * 1.6)) : 0;
        if (on < 0.002) { blocks.hide(i); links.hide(i * 2); links.hide(i * 2 + 1); ranks[i]?.place(p, 0, camera); return; }
        const used = nodes.findIndex((o, k) => k >= L && k - L < ch.merge && o.kids.includes(i)) >= 0;
        const final = finals.has(i);
        const dim = Math.max(used ? 0.45 : 0, final ? 0 : ch.pick * 0.75);
        const w = (n.to - n.from + 1) * PITCH - 0.16;
        p.set(nx(n), ny(n), 0);
        c.copy(m < 0 ? white : violet).lerp(lime, final ? ch.pick : 0);
        const fresh = m >= 0 ? 1 + 0.5 * Math.max(0, 1 - Math.abs(ch.merge - m - 0.8) * 1.4) * (done < MERGES ? 1 : 0) : 1;
        blocks.put(i, p, IDENTITY, w * on, 0.95 * on, 0.5 * on, c, dim, (m < 0 ? 0.5 : 0.85) * fresh);
        blocks.label(i, show(n.text), p, IDENTITY, 0.27, shown(on) * lerp(1, 0.4, dim), 5.6, final && ch.pick > 0.5);
        n.kids.forEach((k, j) => links.line(i * 2 + j, q.set(nx(nodes[k]), ny(nodes[k]) + 0.48, 0), new THREE.Vector3(lerp(nx(n), nx(nodes[k]), 0.5), ny(n) - 0.48, 0), 0.07, mute, on, ch.pick * 0.6));
        if (!n.kids.length) { links.hide(i * 2); links.hide(i * 2 + 1); }
        const parent = nodes.find((o) => o.kids.includes(i)), side = parent && nx(parent) < nx(n) ? 1 : -1;
        ranks[i]?.place(q.set(nx(n) + (side * w) / 2, ny(n) + 0.74, 0.1), on * (1 - ch.pick), camera, side < 0 ? 'left' : 'right');
      });
      blocks.commit(); links.commit();
      for (let i = 0; i < L; i++) {
        const on = here ? stagger(ch.bytes, i, L) : 0;
        if (on < 0.002) { byteCells.hide(i); continue; }
        p.set(nx(nodes[i]), -1.35, 0);
        byteCells.put(i, p, IDENTITY, 1.06 * on, 0.72 * on, 0.3 * on, mute, ch.pick * 0.75, 0.6);
        byteCells.label(i, String(letters[i].charCodeAt(0)), p, IDENTITY, 0.17, shown(on), 0.98);
      }
      byteCells.commit();
      ids.forEach((t, i) => t.place(q.set(nx(nodes[live[i]]), ny(nodes[live[i]]) + 1.25, 0.1), here ? ch.pick : 0, camera));

      // --- Learning ----------------------------------------------------------------------------
      const learning = looking(LEARN_X), r0 = Math.min(ROUNDS, Math.floor(ch.round)), r1 = Math.min(ROUNDS, r0 + 1), f = smooth(ch.round - r0);
      const charX = (round: number, s: (typeof spots)[number]) => s.i * 0.98 + groupOf(rounds[round].words[s.r], s.i) * 0.34;
      spots.forEach((s, i) => {
        const on = learning ? stagger(ch.corpus, i, spots.length) : 0;
        if (on < 0.002) { chars.hide(i); return; }
        const size = (round: number) => { const w = rounds[round].words[s.r]; return w[groupOf(w, s.i)].length > 1 ? 1 : 0; };
        const merged = lerp(size(r0), size(r1), f), justNow = Math.sin(Math.PI * f) * Math.abs(size(r1) + groupOf(rounds[r0].words[s.r], s.i) - size(r0) - groupOf(rounds[r1].words[s.r], s.i)) * 0.4;
        p.set(LEARN_X - 6.4 + lerp(charX(r0, s), charX(r1, s), f), 2.6 - s.r * 1.75, 0);
        chars.put(i, p, IDENTITY, 0.97 * on, 0.97 * on, 0.45 * on, c.copy(white).lerp(violet, merged), 0, 0.72 + justNow);
        chars.label(i, s.ch, p, IDENTITY, 0.24, shown(on), 2);
      });
      chars.commit();
      counts.forEach((t, r) => t.place(q.set(LEARN_X - 7.3, 2.6 - r * 1.75, 0), learning ? stagger(ch.corpus, r, counts.length) : 0, camera, 'right'));
      const shownRound = f > 0.5 ? r1 : r0, fresh = Math.abs(Math.cos(Math.PI * f));
      for (let b = 0; b < SLOTS; b++) {
        const pr = rounds[shownRound].pairs[b], on = learning && pr ? stagger(ch.corpus, b, SLOTS) * fresh : 0;
        if (on < 0.01 || !pr) { pairBars.hide(b); pairNames[b].place(p, 0, camera); continue; }
        const x = LEARN_X + 3.7 + b * 1.42, h = pr.count * 0.6 * on, next = b === 0 && shownRound < ROUNDS;
        pairBars.put(b, p.set(x, -2.9 + h / 2, 0), IDENTITY, 0.95, Math.max(0.03, h), 0.95, next ? amber : mute, 0, 1);
        pairBars.label(b, String(pr.count), q.set(x, -2.9 + h + valueLift(camera, 0.95) - 0.05, 0), camera.quaternion, 0, on, 1.5);
        pairNames[b].set([{ text: pr.a, color: next ? theme.q : theme.ink }, { text: '\u2009+\u2009', color: theme.mute, size: 0.7 }, { text: pr.b, color: next ? theme.q : theme.ink }]);
        pairNames[b].place(q.set(x + 0.15, -3.25, 0.5), on, camera, 'right', 34);
      }
      pairBars.commit();

      // --- Vocabulary --------------------------------------------------------------------------
      const atWall = looking(WALL_X);
      wall.visible = atWall && ch.wall > 0.001;
      wall.count = Math.floor(data.vocab * smooth(ch.wall));
      const n = data.sentence.length;
      data.sentence.forEach((t, i) => {
        const on = atWall ? stagger(ch.light, i, n, 0.8) : 0;
        if (on < 0.002) { words.hide(i); wordIds.hide(i); marks.hide(i * 2); marks.hide(i * 2 + 1); return; }
        const hue = c.set(tokenHues[i % tokenHues.length]);
        p.set(WALL_X - 18.5, 5.2 - i * 2.1, 2);
        words.put(i, p, IDENTITY, 4.6 * on, 1.4 * on, 0.5, hue, 0, 0.5);
        words.label(i, show(t.text), p, IDENTITY, 0.27, shown(on), 4.5);
        wordIds.label(i, String(t.id), q.set(p.x + 4.1, p.y, 2), IDENTITY, 0.2, on, 3.1);
        const reach = smooth((on - 0.3) / 0.7);
        tileAt(t.id, q); q.z = 0.25;
        marks.line(i * 2, new THREE.Vector3(p.x + 5.7, p.y, 2), q, 0.06, hue, reach, 0, 1.2);
        const big = 0.62 * smooth((reach - 0.8) * 5);
        marks.put(i * 2 + 1, q, IDENTITY, big, big, big, hue, 0, 1.4);
      });
      words.commit(); wordIds.commit(); marks.commit();

      // --- Examples ----------------------------------------------------------------------------
      const atRows = looking(SPACE_X);
      cells.forEach((k, i) => {
        const on = atRows ? stagger(ch.rows, k.r, examples.length) : 0;
        if (on < 0.002) { pieces.hide(i); return; }
        p.set(SPACE_X - 1.6 + k.x + k.w / 2, 3.1 - k.r * 1.35, 0);
        pieces.put(i, p, IDENTITY, (k.w - 0.12) * on, 0.98 * on, 0.45 * on, c.set(tokenHues[(i + 1) % tokenHues.length]), 0, 0.52);
        pieces.label(i, show(k.t), p, IDENTITY, 0.24, shown(on), 4);
      });
      pieces.commit();
      typed.forEach((t, r) => t.place(q.set(SPACE_X - 2.2, 3.1 - r * 1.35, 0), atRows ? stagger(ch.rows, r, examples.length) : 0, camera, 'right'));

      // --- Languages ---------------------------------------------------------------------------
      const atLang = looking(LANG_X);
      data.languages.forEach((l, i) => {
        const on = atLang ? stagger(ch.lang, i, 3) : 0, x = LANG_X + (i - 1) * 6.8, h = l.tokens * 0.18 * on;
        if (on < 0.002) langBars.hide(i);
        else {
          langBars.put(i, p.set(x, h / 2, 0), IDENTITY, 2, Math.max(0.03, h), 2, c.set(tokenHues[i + 1]));
          langBars.label(i, `${l.tokens}`, q.set(x, h + valueLift(camera, 2) + 0.1, 0), camera.quaternion, 0, on, 2.4);
        }
        langNames[i].place(q.set(x, -0.8, 1.2), on, camera);
        langText[i].place(q.set(x, -1.6, 1.2), on, camera);
      });
      langBars.commit();
    };
  },
};

/** Printed text waits until its block is nearly full size. */
const shown = (on: number) => smooth((on - 0.55) / 0.45);
/** Room for a token's text in the example rows. */
function width(t: string) { return Math.max(1, t.length * 0.45 + 0.55); }
