import * as THREE from 'three';
import type { Lesson } from '../../engine/lesson.ts';
import { Tag } from '../../engine/text.ts';
import { fonts, theme, tokenHues } from '../../engine/theme.ts';
import { lerp, smooth, stagger } from '../../engine/timeline.ts';
import { corpus, merge, train } from '../../math/bpe.ts';
import { Cells, IDENTITY, valueLift } from '../../objects/Cells.ts';
import { loadData } from '../data.ts';

interface Row { text: string; tokens: string[]; ids: number[]; bytes: number[]; lens: number[] }
/** Written by tools/export_series.py from GPT-2's own tokenizer. */
interface TokenData {
  vocab: number;
  word: { word: string; steps: Array<{ at: number; a: string; b: string; rank: number }>; tokens: string[]; ids: number[] };
  sentence: Array<{ text: string; id: number }>;
  sets: Record<'shapes' | 'numbers' | 'letters' | 'bytes', Row[]>;
  paragraph: { bytes: number; words: number; tokens: number };
  languages: Array<{ name: string; text: string; chars: number; tokens: number }>;
}

/** Spaces belong to tokens, so they must be visible. */
const show = (s: string) => s.replaceAll(' ', '·');
const MERGES = 11, ROUNDS = 7;
// Each part of the lecture has its own place in the scene.
const LEARN_X = 60, APPLY_X = 100, WALL_X = 140, SPACE_X = 220, LANG_X = 280, NUM_X = 340, LETTER_X = 400, SCRIPT_X = 460, COUNT_X = 520;
/** Words the rules are tried on; the first is the one the narration starts with. */
const TRIED = ['lowest', 'newer'];
const PITCH = 1.22, LEVEL = 1.75;
const rounds = train(corpus, ROUNDS);

export const tokensLesson: Lesson = {
  id: 'tokens',
  title: 'From text to tokens',
  summary: 'Why tokens, bytes, merges and how they are learned, the vocabulary, its oddities, and what tokens cost.',
  channels: { text: 0, bytes: 0, merge: 0, pick: 0, corpus: 0, round: 0, apply: 0, wall: 0, light: 0, eot: 0, shapes: 0, numbers: 0, letters: 0, scripts: 0, lang: 0, count: 0 },
  firstShot: { x: 0, y: 0.4, z: 0, r: 23, az: -10, el: 8 },
  steps: [
    {
      id: 'text', title: 'A model only reads numbers', formula: 'tok.map',
      notes: 'Before a model can do anything with a sentence, the text has to become a list of whole numbers. That step is called tokenization, and it looks like a detail. It is not. We follow one word through it, the word tokenization, with the space in front of it, which the dot marks.',
      moves: [{ ch: 'text', to: 1, at: 0.2, dur: 8, ease: 'linear' }],
    },
    {
      id: 'why', title: 'One number per letter, or per word?',
      notes: 'Why not simply give every letter its own number? Take a plain paragraph of 54 words. Counted in characters, letters, spaces and punctuation together, it is 281 numbers long. Counted in words it is only 54. Longer lists are expensive: the model compares every position with every earlier one, so the work grows with the square of the length.',
      shot: { x: COUNT_X, y: 3.4, z: 0, r: 32, az: -10, el: 8 }, shotDur: 3,
      moves: [{ ch: 'count', to: 0.34, at: 3.5, dur: 3, ease: 'linear' }, { ch: 'count', to: 0.67, at: 11, dur: 3, ease: 'linear' }],
    },
    {
      id: 'words', title: 'Words are not enough either',
      notes: 'So why not one number per word? Because there is no end to words. Names, typos, new words, other languages. Any fixed list of words will miss some, and a missing word cannot be read at all. What we want sits in between. GPT-2 reads that same paragraph as 61 pieces: here every word is one piece, and the other 7 are punctuation marks. A rare word would be split into several.',
      shot: { x: COUNT_X, y: 3.4, z: 0, r: 31, az: -16, el: 10 }, shotDur: 20,
      moves: [{ ch: 'count', to: 1, at: 13, dur: 4, ease: 'linear' }],
    },
    {
      id: 'bytes', title: 'Start from bytes', formula: 'tok.bytes',
      notes: 'The pieces are built from the bottom. Every text on a computer is already stored as bytes, and there are only 256 different byte values. So if the 256 bytes are in our list, nothing can ever be missing. Any language, any symbol, any emoji can be written with them. But thirteen numbers for one word is wasteful, so next we join bytes that often appear together.',
      shot: { x: 0, y: 0.4, z: 0, r: 23, az: -10, el: 8 }, shotDur: 3,
      moves: [{ ch: 'count', to: 0, at: 0, dur: 0.8 }, { ch: 'bytes', to: 1, at: 3, dur: 9, ease: 'linear' }],
    },
    {
      id: 'scripts', title: 'Not every character is one byte',
      notes: 'One byte is one English letter, but not one character in general. The letter a is one byte. An e with an accent is two. A Hindi letter is three, and an emoji is four. Here each small block is one byte, and the colour shows which token it belongs to. The robot emoji becomes three tokens.',
      shot: { x: SCRIPT_X, y: 1, z: 0, r: 27, az: -12, el: 8 }, shotDur: 3,
      moves: [{ ch: 'scripts', to: 1, at: 2.5, dur: 14, ease: 'linear' }],
    },
    {
      id: 'merge', title: 'Merge pairs, in a fixed order', formula: 'tok.vocab',
      notes: 'Now the merging. GPT-2 carries a fixed list of 50,000 merge rules, in order. We look at our bytes and apply the rule with the lowest number that fits. Rule number 1 joins a space and a t. Rule 6 joins o and n, rule 10 gives at. Each new block sits above the two it joins, and the number beside it is the rule that made it.',
      shot: { x: -2.6, y: 3.7, z: 0, r: 32, az: -12, el: 7 }, shotDur: 3,
      moves: [{ ch: 'scripts', to: 0, at: 0, dur: 0.8 }, { ch: 'bytes', to: 0, at: 0, dur: 0.7, ease: 'linear' }, { ch: 'merge', to: 7, at: 11, dur: 14, ease: 'linear' }],
    },
    {
      id: 'last', title: 'The last merges',
      notes: 'A rule can use the result of an earlier rule, so the pieces grow like a tree, and the order matters. The last rules here are rare ones. Iz and ation become ization at rule 1,379. And space to with ken becomes the whole word token at rule 10,986. One thing never happens: a merge never crosses from one word into the next. The text is first cut at spaces and punctuation, and each part is merged on its own.',
      shot: { x: -2.6, y: 4.1, z: 0, r: 34, az: -16, el: 6 }, shotDur: 20,
      moves: [{ ch: 'merge', to: MERGES, at: 2, dur: 13, ease: 'linear' }],
    },
    {
      id: 'pick', title: 'Two tokens are left', formula: 'tok.vocab',
      notes: 'No rule joins the two blocks that remain, so we stop. Thirteen bytes have become two tokens: space token, and ization. Each has a fixed number, 11241 and 1634. These two numbers are all the model receives. It never sees the letters inside. That is why a model can struggle to spell a word, or to count the letters in it.',
      shot: { x: -1.4, y: 3.4, z: 0, r: 31, az: -8, el: 7 }, shotDur: 18,
      moves: [{ ch: 'pick', to: 1, at: 1, dur: 2 }],
    },
    {
      id: 'decode', title: 'And back to text',
      notes: 'The way back is much simpler. Every number in the vocabulary stands for a fixed string of bytes, so decoding is only a lookup. Take the numbers, fetch their bytes, and place them one after another. Watch the tree fold back down.',
      shot: { x: -1, y: 3.6, z: 0, r: 31, az: -12, el: 8 }, shotDur: 3,
      moves: [{ ch: 'pick', to: 0, at: 0, dur: 0.8 }, { ch: 'merge', to: 0, at: 13, dur: 10, ease: 'linear' }, { ch: 'bytes', to: 1, at: 23, dur: 2.5, ease: 'linear' }],
    },
    {
      id: 'corpus', title: 'Where do the merges come from?', formula: 'tok.train',
      notes: 'Who wrote the 50,000 rules? Nobody. They are counted from text, once, before the model is trained. Here is a tiny training text with only four words, and how often each one occurs: low, lower, newest and widest. We start with every letter on its own.',
      shot: { x: LEARN_X + 0.6, y: 0.2, z: 0, r: 29, az: -12, el: 8 }, shotDur: 3,
      moves: [{ ch: 'text', to: 0, at: 0, dur: 0.8 }, { ch: 'corpus', to: 1, at: 3, dur: 9, ease: 'linear' }],
    },
    {
      id: 'pairs', title: 'Count the neighbouring pairs', formula: 'tok.train',
      notes: 'The only thing the method does is count. For every pair of neighbouring symbols, how often does it appear, taking into account how often each word occurs? The bars show the answer. E followed by s appears six times in newest and three in widest, so nine. S followed by t also appears nine times. Those are the two leaders.',
      shot: { x: LEARN_X + 1.4, y: -0.2, z: 0, r: 30, az: -6, el: 10 }, shotDur: 20,
      moves: [],
    },
    {
      id: 'learn', title: 'Merge the winner, count again', formula: 'tok.train',
      notes: 'We take the winner, e s, and from now on treat it as one symbol. When two pairs are tied, the one seen first is taken. Then we count again from the start, because the neighbours have changed. Now the leading pair is es followed by t, nine times. We merge that too, and est becomes one symbol. Two rules learned, by counting alone.',
      shot: { x: LEARN_X + 0.6, y: 0.2, z: 0, r: 29, az: -12, el: 8 }, shotDur: 3,
      moves: [{ ch: 'round', to: 1, at: 7, dur: 1.8 }, { ch: 'round', to: 2, at: 21, dur: 1.8 }],
    },
    {
      id: 'learn2', title: 'Repeat, and words appear', formula: 'tok.train',
      notes: 'Carry on. Next l and o join, seven times. Then lo and w, so that low is now a single symbol. Look at what is happening. Nobody told the method anything about English, yet it found low, a real word, and est, a real ending. Frequent things become single pieces. Rare things stay in parts.',
      shot: { x: LEARN_X + 0.6, y: 0.2, z: 0, r: 30, az: -18, el: 9 }, shotDur: 20,
      moves: [{ ch: 'round', to: 3, at: 2.5, dur: 1.8 }, { ch: 'round', to: 4, at: 5, dur: 1.8 }],
    },
    {
      id: 'learn3', title: 'Seven rounds', formula: 'tok.train',
      notes: 'Three more rounds: n and e, then ne and w, then new and est. Newest is now one symbol, because it was the most frequent word that was still in parts. Each round adds one entry to the vocabulary. GPT-2 did this 50,000 times on a very large collection of web text, and the list of merges it found is the list we used a moment ago.',
      shot: { x: LEARN_X + 0.6, y: 0.2, z: 0, r: 29, az: -8, el: 8 }, shotDur: 20,
      moves: [{ ch: 'round', to: 5, at: 1, dur: 1.4 }, { ch: 'round', to: 6, at: 2.8, dur: 1.4 }, { ch: 'round', to: ROUNDS, at: 4.6, dur: 1.4 }],
    },
    {
      id: 'apply', title: 'Use the rules on new words', formula: 'tok.train',
      notes: 'Now use our seven rules on words. Take lowest, which was not in the training text at all. The rules apply in the order they were learned, and it ends as two pieces, low and est. Then newer. It becomes new, e, r. So a word the method has never seen is still readable, in sensible parts.',
      shot: { x: APPLY_X, y: 0.3, z: 0, r: 27, az: -12, el: 8 }, shotDur: 3,
      moves: [{ ch: 'apply', to: ROUNDS, at: 5, dur: 16, ease: 'linear' }],
    },
    {
      id: 'vocabulary', title: 'The vocabulary', formula: 'tok.vocab',
      notes: 'Here is the whole vocabulary of GPT-2, one small tile for each token, in the order of their numbers: 50,257 of them. First the 256 bytes, then the 50,000 merges in the order they were learned, and one special token at the very end. Pieces that were common were merged early, so they have low numbers.',
      shot: { x: WALL_X - 7, y: 1.8, z: 0, r: 62, az: -16, el: 7 }, shotDur: 3,
      moves: [{ ch: 'wall', to: 1, at: 3, dur: 14, ease: 'linear' }],
    },
    {
      id: 'sentence', title: 'Our sentence as numbers',
      notes: 'Let us find our sentence in it. The small robot climbed the old tower. Seven words, and here seven tokens. The is 464, a low number for a very common word. Climbed is 19,952, further down the list. From this point on, for the model, the sentence is simply these seven numbers in this order. In the next lecture each number gets a vector.',
      shot: { x: WALL_X - 5, y: 1.8, z: 0, r: 60, az: -8, el: 9 }, shotDur: 20,
      moves: [{ ch: 'light', to: 1, at: 2, dur: 16, ease: 'linear' }],
    },
    {
      id: 'eot', title: 'One token is not text',
      notes: 'The last tile, number 50256, is special. It never comes out of merging. It marks the end of a document, so that during training the model knows one text has finished and an unrelated one begins. Chat models add more special tokens of this kind, to mark who is speaking.',
      shot: { x: WALL_X, y: 0.6, z: 0, r: 60, az: -12, el: 10 }, shotDur: 18,
      moves: [{ ch: 'eot', to: 1, at: 2, dur: 2 }],
    },
    {
      id: 'spaces', title: 'Small changes, different tokens',
      notes: 'Small changes to a word can change its tokens completely. With a space in front, robot is one token. Without the space it is two, ro and bot. With a capital letter it is one again, but a different one. In all capitals it splits into two. And the plural has its own token. To the model these are different inputs that it has to learn to connect.',
      shot: { x: SPACE_X - 1, y: 1.1, z: 0, r: 29, az: -12, el: 7 }, shotDur: 3,
      moves: [{ ch: 'shapes', to: 1, at: 2.5, dur: 16, ease: 'linear' }],
    },
    {
      id: 'numbers', title: 'Numbers are cut strangely',
      notes: 'Numbers suffer the most. Seven is one token. 2026 is cut into 20 and 26. A million is cut into 100 and 0000. Longer numbers are split in places that follow how often digit groups appeared in the text, not place value. So the model has to learn arithmetic over pieces of uneven size.',
      shot: { x: NUM_X - 1, y: 1.1, z: 0, r: 29, az: -10, el: 8 }, shotDur: 3,
      moves: [{ ch: 'shapes', to: 0, at: 0, dur: 0.8 }, { ch: 'numbers', to: 1, at: 2.5, dur: 16, ease: 'linear' }],
    },
    {
      id: 'letters', title: 'Counting letters is hard',
      notes: 'Now the famous one. With a space in front, strawberry is a single token. The model gets one number, and no direct view of the letters inside. Without the space it is st, raw, berry. And here is a strange one. SolidGoldMagikarp, a user name, is one token. Researchers found in 2023 that GPT-3, with this same tokenizer, often could not repeat it.',
      shot: { x: LETTER_X - 1, y: 0.8, z: 0, r: 28, az: -12, el: 8 }, shotDur: 3,
      moves: [{ ch: 'numbers', to: 0, at: 0, dur: 0.8 }, { ch: 'letters', to: 1, at: 2.5, dur: 15, ease: 'linear' }],
    },
    {
      id: 'languages', title: 'Not every language pays the same',
      notes: 'The same short sentence costs 6 tokens in English, 12 in German and 35 in Hindi. The reason is that GPT-2 counted its merges on mostly English text, so English words became single pieces while Hindi stayed close to bytes. More tokens means slower and more expensive, and less room to remember.',
      shot: { x: LANG_X - 1.6, y: 2.5, z: 0, r: 31, az: -14, el: 10 }, shotDur: 3,
      moves: [{ ch: 'letters', to: 0, at: 0, dur: 0.8 }, { ch: 'lang', to: 1, at: 2.5, dur: 7, ease: 'linear' }],
    },
    {
      id: 'recap', title: 'What a token is',
      notes: 'To sum up. A token is a piece of text with a number. The pieces are found by counting which neighbours occur together, starting from bytes, so any text can be written with them. GPT-2 has 50,257, and it reads at most 1,024 at a time, which is about 900 words of text like that paragraph. Next: what the model does with a number. It turns it into a vector.',
      shot: { x: COUNT_X, y: 3.4, z: 0, r: 31, az: -6, el: 9 }, shotDur: 3,
      moves: [{ ch: 'lang', to: 0, at: 0, dur: 0.8 }, { ch: 'count', to: 0, at: 0, dur: 0.1 }, { ch: 'count', to: 0.34, at: 3, dur: 3, ease: 'linear' }, { ch: 'count', to: 0.67, at: 10, dur: 3, ease: 'linear' }, { ch: 'count', to: 1, at: 17, dur: 3, ease: 'linear' }],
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

    // --- Rows of examples: one set at each place. A row is a string and the pieces it is cut into. ----
    const rowSet = (x: number, list: Row[], gap: number, byByte = false) => {
      const widths = (r: Row) => (byByte ? r.lens.map((n) => n * 1.15) : r.tokens.map(width));
      const cells = list.flatMap((row, r) => {
        const w = widths(row);
        let left = 0;
        return row.tokens.flatMap((t, i) => {
          const here = { r, i, left, w: w[i] };
          left += w[i] + (byByte ? 0.25 : 0);
          if (!byByte) return [{ ...here, text: show(t), id: String(row.ids[i]) }];
          const start = row.lens.slice(0, i).reduce((a, b) => a + b, 0);
          return Array.from({ length: row.lens[i] }, (_, k) => ({ ...here, left: here.left + k * 1.15, w: 1.15, text: String(row.bytes[start + k]), id: '' }));
        });
      });
      const blocks = new Cells(root, cells.length, { text: true, slot: 640 }), ids = new Cells(root, cells.length, { text: true });
      const typed = list.map((r) => new Tag(root, [{ text: `“${r.text}”`, weight: 500, font: fonts.mono }], 0.8));
      const y = (r: number) => ((list.length - 1) / 2 - r) * gap + 0.3;
      return (grown: number, near: boolean) => {
        cells.forEach((k, n) => {
          const on = near ? stagger(grown, k.r, list.length, 0.85) : 0;
          if (on < 0.002) { blocks.hide(n); ids.hide(n); return; }
          p.set(x - 1.6 + k.left + k.w / 2, y(k.r), 0);
          blocks.put(n, p, IDENTITY, (k.w - 0.12) * on, 0.98 * on, 0.45 * on, c.set(tokenHues[(k.i + 1) % tokenHues.length]), 0, 0.52);
          blocks.label(n, k.text, p, IDENTITY, 0.27, shown(on), byByte ? 3.2 : 4);
          if (k.id) ids.label(n, k.id, q.set(p.x, p.y - 0.78, 0.3), IDENTITY, 0.15, shown(on), 1.7); else ids.hide(n);
        });
        blocks.commit(); ids.commit();
        typed.forEach((t, r) => t.place(q.set(x - 2.3, y(r), 0), near ? stagger(grown, r, list.length, 0.85) : 0, camera, 'right'));
      };
    };
    const shapes = rowSet(SPACE_X, data.sets.shapes, 1.8), numbers = rowSet(NUM_X, data.sets.numbers, 1.8);
    const letterRows = rowSet(LETTER_X, data.sets.letters, 2.4), scripts = rowSet(SCRIPT_X, data.sets.bytes, 1.9, true);

    // --- The same paragraph, counted three ways -------------------------------------------------------
    const counted = ([['characters', data.paragraph.bytes], ['words', data.paragraph.words], ['tokens', data.paragraph.tokens]] as const);
    const countBars = new Cells(root, 3, { text: true, shadow: true }), countNames = counted.map(([n]) => new Tag(root, n, 0.9));
    const countTitle = new Tag(root, [{ text: 'one paragraph, counted in', color: theme.mute, weight: 500 }], 0.85);

    // --- New words under the learned rules ------------------------------------------------------------
    const tried = TRIED.map((w) => {
      const after = [[...w]];
      for (let r = 0; r < ROUNDS; r++) after.push(merge(after[r], rounds[r].pairs[0].a, rounds[r].pairs[0].b));
      return after;
    });
    const triedCells = TRIED.map((w) => new Cells(root, w.length, { text: true }));
    const rule = new Tag(root, ' ', 1, true);
    const endMark = new Cells(root, 1);
    const endTag = new Tag(root, `${data.sentence.length ? '<|endoftext|>' : ''}  50256`, 0.9, true);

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
        const parentAt = nodes.findIndex((o) => o.kids.includes(i)), used = parentAt < 0 ? 0 : smooth((ch.merge - (parentAt - L)) * 2);
        const final = finals.has(i);
        const dim = Math.max(0.45 * used, final ? 0 : ch.pick * 0.75);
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
        const merged = lerp(size(r0), size(r1), f), justNow = Math.sin(Math.PI * f) * Math.abs(size(r1) - size(r0)) * 0.4;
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
      wall.setColorAt(data.vocab - 1, c.copy(violet).multiplyScalar(0.3).lerp(lime, ch.eot));
      wall.instanceColor!.needsUpdate = true;
      tileAt(data.vocab - 1, q).z = 0.6;
      if (!atWall || ch.eot < 0.002) endMark.hide(0); else endMark.put(0, q, IDENTITY, 0.7 * ch.eot, 0.7 * ch.eot, 0.7 * ch.eot, lime, 0, 1.4);
      endMark.commit();
      endTag.place(q.set(q.x + 0.6, q.y - 1.4, q.z), atWall ? ch.eot : 0, camera, 'left');

      // --- Examples ----------------------------------------------------------------------------
      shapes(ch.shapes, looking(SPACE_X));
      numbers(ch.numbers, looking(NUM_X));
      letterRows(ch.letters, looking(LETTER_X));
      scripts(ch.scripts, looking(SCRIPT_X));

      // --- Counted three ways ------------------------------------------------------------------
      const atCount = looking(COUNT_X);
      counted.forEach(([, v], i) => {
        const on = atCount ? smooth(ch.count * 3 - i) : 0, x = COUNT_X + (i - 1) * 5.4, h = Math.max(0.05, (v / data.paragraph.bytes) * 5.6) * on;
        if (on < 0.002) countBars.hide(i);
        else {
          countBars.put(i, p.set(x, h / 2, 0), IDENTITY, 2, h, 2, i === 2 ? lime : mute, 0, 1);
          countBars.label(i, String(v), q.set(x, h + valueLift(camera, 2), 0), camera.quaternion, 0, on, 2.4);
        }
        countNames[i].place(q.set(x, -0.9, 1.2), on, camera);
      });
      countBars.commit();
      countTitle.place(q.set(COUNT_X + 2.8, 4.8, 0), atCount ? smooth(ch.count * 3) : 0, camera);

      // --- New words ---------------------------------------------------------------------------
      const atApply = looking(APPLY_X), a0 = Math.min(ROUNDS, Math.floor(ch.apply)), a1 = Math.min(ROUNDS, a0 + 1), af = smooth(ch.apply - a0);
      tried.forEach((after, w) => {
        const place = (round: number, i: number) => i * 1.05 + groupOf(after[round], i) * 0.4;
        [...TRIED[w]].forEach((letter, i) => {
          if (!atApply) { triedCells[w].hide(i); return; }
          const merged = lerp(after[a0][groupOf(after[a0], i)].length > 1 ? 1 : 0, after[a1][groupOf(after[a1], i)].length > 1 ? 1 : 0, af);
          p.set(APPLY_X - 3.4 + lerp(place(a0, i), place(a1, i), af), 1.6 - w * 2.6, 0);
          triedCells[w].put(i, p, IDENTITY, 1.04, 1.04, 0.45, c.copy(white).lerp(violet, merged), 0, 0.75);
          triedCells[w].label(i, letter, p, IDENTITY, 0.26, 1, 2);
        });
        triedCells[w].commit();
      });
      const using = rounds[Math.max(0, Math.ceil(ch.apply - 1e-6) - 1)].pairs[0];
      rule.set([{ text: `rule ${Math.max(1, Math.ceil(ch.apply - 1e-6))}:  `, color: theme.mute }, { text: `${using.a} + ${using.b}`, color: theme.q }]);
      rule.place(q.set(APPLY_X, 4, 0), atApply ? smooth(ch.apply * 3) : 0, camera);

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
function width(t: string) { return Math.max(1.5, t.length * 0.45 + 0.55); }
