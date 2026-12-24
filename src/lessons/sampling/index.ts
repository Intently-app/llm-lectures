import * as THREE from 'three';
import type { Lesson } from '../../engine/lesson.ts';
import { fmt, Tag } from '../../engine/text.ts';
import { fonts, theme, tokenHues } from '../../engine/theme.ts';
import { lerp, smooth, stagger } from '../../engine/timeline.ts';
import { choose, draw } from '../../math/sampling.ts';
import { Cells, IDENTITY, valueLift } from '../../objects/Cells.ts';
import { loadBytes, loadData } from '../data.ts';

/** Written by tools/export_series.py from the real model. */
interface SamplingData {
  prompt: string; vocab: number; names: string[];
  curve: Array<{ rank: number; p: number }>; nucleus: Record<string, number>;
  greedy: string; sampled: string[];
  top: Array<{ logit: number }>; sure: { prompt: string; names: string[]; p: number[] };
}

const N = 12, PITCH = 2.05, TALL = 7.4; // bars shown, their distance, and height for probability 1
const REST = N; // the bar for every other token
const TAIL_X = 80, TEXT_X = 160, RUNS_X = 240;
const DRAWS = 1000, SEEDS = [0, 1, 3]; // which real sampled texts stand side by side
const K_OFF = 40;
const SAMPLE = 1; // which real sampled text to show

export const samplingLesson: Lesson = {
  id: 'sampling',
  title: 'Choosing the next word',
  summary: 'From 50,257 scores to one word: greedy, temperature, top-k, top-p and the random draw.',
  channels: { raw: 1, other12: 0, other: 0, counting: 0, tally: 0, runs: 0, prompt: 0, bars: 0, tail: 0, marks: 0, greedy: 0, sampled: 0, tau: 1, k: K_OFF, p: 1, strip: 0, needle: 0, u: 0.05 },
  firstShot: { x: -0.4, y: 2.4, z: 0, r: 41, az: -13, el: 8 },
  steps: [
    {
      id: 'scores', title: 'A score for every token', formula: 'sam.scores', drift: 4,
      notes: 'The text so far is: the robot opened the door and saw. The vector at the end of the model is compared with every one of the 50,257 rows of the token table, and each comparison gives one score. These are the twelve highest. They are all negative, near minus 80. That is fine, because only the differences between them matter.',
      shot: { x: -0.4, y: 2.4, z: 0, r: 41, az: -13, el: 8 }, shotDur: 2,
      moves: [{ ch: 'prompt', to: 1, at: 0.2, dur: 0.8 }, { ch: 'bars', to: 1, at: 1, dur: 6, ease: 'linear' }],
    },
    {
      id: 'probs', title: 'Softmax: scores become probabilities', formula: 'sam.scores', drift: -4,
      notes: 'Softmax turns the scores into probabilities, all positive and adding to 1. These are GPT-2\'s real numbers. The word a gets 18 percent, the gets 16, that gets 8, and then it falls quickly. Notice how a small difference in score, less than one point between a and that, becomes a ratio of more than two.',
      shot: { x: -0.4, y: 2.6, z: 0, r: 40, az: -7, el: 8 }, shotDur: 2.4,
      moves: [{ ch: 'raw', to: 0, at: 4, dur: 2 }],
    },
    {
      id: 'rest', title: 'Almost half is elsewhere', formula: 'sam.scores', drift: 4,
      notes: 'Twelve words are drawn here, but the vocabulary is far larger. The grey bar is all the other 50,245 tokens put together, and it holds 45 percent. So almost half of the probability is spread over words that you cannot see on this picture. Any method for choosing has to decide what to do with them.',
      shot: { x: 1, y: 3, z: 0, r: 40, az: -15, el: 10 }, shotDur: 2.4,
      moves: [{ ch: 'other12', to: 1, at: 2, dur: 2 }],
    },
    {
      id: 'tail', title: 'The long tail', formula: 'sam.scores', drift: -4,
      notes: 'Here are all 50,257 tokens, from the most likely on the left to the least likely on the right. Both directions use a logarithmic scale: each step along the floor is ten times as many tokens, and each step down is ten times less likely. The curve falls all the way, over many powers of ten.',
      shot: { x: TAIL_X - 1, y: 2.4, z: 0, r: 40, az: -13, el: 8 }, shotDur: 2.8,
      moves: [{ ch: 'other12', to: 0, at: 0, dur: 0.5 }, { ch: 'tail', to: 1, at: 2, dur: 7, ease: 'linear' }],
    },
    {
      id: 'marks', title: 'Half, ninety, ninety nine', formula: 'sam.scores', drift: 4,
      notes: 'Count from the left and add up the probabilities. Eight tokens are enough to reach half. To reach 90 percent you need 1,476 tokens. To reach 99 percent you need 8,541. And the remaining 1 percent is shared by more than 40,000 tokens, each of them almost impossible in this place.',
      shot: { x: TAIL_X - 1, y: 2.4, z: 0, r: 40, az: -13, el: 8 }, shotDur: 2,
      moves: [{ ch: 'marks', to: 1, at: 2.5, dur: 9, ease: 'linear' }],
    },
    {
      id: 'far', title: 'Why the tail matters', formula: 'sam.scores', drift: -4,
      notes: 'One draw in ten lands beyond rank 1,476. Each of those words is very unlikely, but a text is many draws long, so in a paragraph some of them will be picked. And a strange word does not pass: it becomes part of the text, and everything after it is built on top of it.',
      shot: { x: TAIL_X, y: 2.2, z: 0, r: 40, az: -4, el: 12 }, shotDur: 3,
      moves: [],
    },
    {
      id: 'greedy', title: 'Always take the best?', formula: 'sam.greedy', drift: 4,
      notes: 'The simplest rule is to take the most likely word every time. This is called greedy decoding, and what you are reading is GPT-2\'s real output. It begins well enough: a man standing in the doorway. There is no random step, so the same text comes out on every run.',
      shot: { x: TEXT_X, y: 0, z: 0, r: 34, az: -9, el: 5 }, shotDur: 2.8,
      moves: [{ ch: 'greedy', to: 1, at: 2, dur: 14, ease: 'linear' }],
    },
    {
      id: 'loops', title: 'Greedy walks in circles', formula: 'sam.greedy', drift: -4,
      notes: 'Look at the red words. The same question comes back, and small models often go on like this for a long time. One reason is that the model is good at copying: once a line has appeared, seeing it again looks likely. Greedy takes that likely path every time, and nothing random ever pushes it off. For a short factual answer this is fine. For a story it is not.',
      shot: { x: TEXT_X - 2, y: 0, z: 0, r: 29, az: -4, el: 7 }, shotDur: 18,
      moves: [],
    },
    {
      id: 'penalty', title: 'A patch for loops', formula: 'sam.greedy', drift: 5,
      notes: 'One common patch is a repetition penalty: before choosing, lower the score of every token that already appeared in the text. It helps to break loops. But it is blunt, because some words should repeat: the, a, or the name of the person the story is about. So it is used gently. The other way out is to stop always taking the top word.',
      shot: { x: TEXT_X + 2, y: 0.4, z: 0, r: 36, az: -13, el: 8 }, shotDur: 14,
      moves: [],
    },
    {
      id: 'cool', title: 'A low temperature', formula: 'sam.temp', drift: 4,
      notes: 'Temperature is the same tau as in the softmax lecture, now applied to all 50,257 scores. Lower it to one half and the gaps between scores double. The best word rises from 18 to 50 percent, and almost the whole tail disappears. The twelve words now hold more than 99 percent.',
      shot: { x: -0.4, y: 2.4, z: 0, r: 41, az: -13, el: 8 }, shotDur: 2.8,
      moves: [{ ch: 'tau', to: 0.5, at: 7, dur: 6 }],
    },
    {
      id: 'cold', title: 'Near zero it is greedy again', formula: 'sam.temp', drift: -4,
      notes: 'Lower it further, to 0.2. Now the word a has 68 percent and the has 31, and everything else is nearly gone. As the temperature goes towards zero, one word takes it all, and we are back at greedy decoding with its loops. So a very low temperature is safe, and dull.',
      shot: { x: -0.4, y: 3, z: 0, r: 41, az: -6, el: 9 }, shotDur: 3,
      moves: [{ ch: 'tau', to: 0.2, at: 4, dur: 6 }],
    },
    {
      id: 'warm', title: 'A high temperature', formula: 'sam.temp', drift: 4,
      notes: 'Now raise it to 1.5. The gaps shrink and the bars flatten. The best word falls to 3 percent, and everything outside these twelve has 88. Almost nine draws in ten land in the tail. So temperature alone is a blunt tool: more variety always brings more nonsense with it.',
      shot: { x: -0.4, y: 2.4, z: 0, r: 41, az: -13, el: 8 }, shotDur: 2.8,
      moves: [{ ch: 'tau', to: 1.5, at: 3, dur: 7 }],
    },
    {
      id: 'topk', title: 'Top-k: keep a fixed number', formula: 'sam.topk', drift: -4,
      notes: 'The first repair is to cut the tail off. Keep the k most likely words, remove everything else, and scale what is left back up to 1. Here k is 5. The five words had 47 percent between them, and now they share the whole of it. No draw can ever land in the tail.',
      shot: { x: -0.4, y: 2.4, z: 0, r: 41, az: -13, el: 8 }, shotDur: 2.4,
      moves: [{ ch: 'tau', to: 1, at: 0, dur: 1.5 }, { ch: 'k', to: 5, at: 5, dur: 6 }],
    },
    {
      id: 'sure', title: 'A sentence where the model is sure', formula: 'sam.scores', drift: 4,
      notes: 'But compare another text, the one from the lecture on heads: the small robot climbed the old tower, the small robot climbed the old. Here the model has almost no doubt. The word tower alone has 96 percent. These are two very different shapes, coming from the same model.',
      shot: { x: -0.4, y: 4, z: 0, r: 43, az: -13, el: 8 }, shotDur: 2,
      moves: [{ ch: 'k', to: K_OFF, at: 0, dur: 0.8 }, { ch: 'other', to: 1, at: 4, dur: 3 }],
    },
    {
      id: 'onefits', title: 'One k cannot fit both', formula: 'sam.topk', drift: -4,
      notes: 'Apply k equal to 5 to both. For the sure sentence it keeps the right word, and also four words that had almost no chance. For the open sentence it throws away more than half of the probability. A fixed number is too many in one place and too few in another.',
      shot: { x: -1, y: 2.6, z: 0, r: 39, az: -6, el: 10 }, shotDur: 2.6,
      moves: [{ ch: 'k', to: 5, at: 2, dur: 2 }, { ch: 'other', to: 0, at: 11, dur: 3 }],
    },
    {
      id: 'topp', title: 'Top-p: keep a share', formula: 'sam.topp', drift: 4,
      notes: 'The better idea is to keep a share and not a number. Take the smallest group of words, from the top, that together reach P. This is called nucleus sampling. With P equal to one half, that is eight words here. The count is whatever it needs to be.',
      shot: { x: -0.4, y: 2.4, z: 0, r: 41, az: -13, el: 8 }, shotDur: 2.4,
      moves: [{ ch: 'k', to: K_OFF, at: 0, dur: 0.8 }, { ch: 'p', to: 0.5, at: 5, dur: 6 }],
    },
    {
      id: 'follows', title: 'The cut follows the model', formula: 'sam.topp', drift: -4,
      notes: 'Now set P to 0.9, a common value. For the open sentence that keeps 1,476 tokens: the model is unsure, so many words stay in play. For the sure sentence it keeps exactly one. The same setting is wide where there is real choice and narrow where there is none.',
      shot: { x: -0.4, y: 2.6, z: 0, r: 41, az: -13, el: 9 }, shotDur: 2.6,
      moves: [{ ch: 'p', to: 0.9, at: 1, dur: 3 }, { ch: 'other', to: 1, at: 9, dur: 3 }, { ch: 'other', to: 0, at: 19, dur: 3 }],
    },
    {
      id: 'order', title: 'The settings work in order', formula: 'sam.topp', drift: 4,
      notes: 'In practice these are combined, and usually applied in this order. First the temperature reshapes all the scores. Then top-k cuts to a number. Then top-p trims that to a share. Here the temperature is 0.8, k is 10, and P is 0.9. What survives is a short list of sensible words.',
      shot: { x: -0.4, y: 2.4, z: 0, r: 41, az: -13, el: 8 }, shotDur: 2.4,
      moves: [{ ch: 'p', to: 1, at: 0, dur: 1 }, { ch: 'tau', to: 0.8, at: 3, dur: 2 }, { ch: 'k', to: 10, at: 8, dur: 2 }, { ch: 'p', to: 0.9, at: 13, dur: 2 }],
    },
    {
      id: 'draw', title: 'Then draw', formula: 'sam.draw', drift: -4,
      notes: 'Now lay the remaining probabilities end to end. Together they have length exactly 1. Pick a random number between 0 and 1, and see which piece it lands in. That word is the next one. A wide piece is hit more often than a narrow one, but any piece that survived can be hit.',
      shot: { x: -0.4, y: 0.4, z: 0, r: 44, az: -11, el: 9 }, shotDur: 2.4,
      moves: [{ ch: 'tau', to: 1, at: 0, dur: 1 }, { ch: 'k', to: K_OFF, at: 0, dur: 1 }, { ch: 'p', to: 0.5, at: 0, dur: 1 }, { ch: 'strip', to: 1, at: 1, dur: 2.5 }, { ch: 'needle', to: 1, at: 4, dur: 0.6 }, { ch: 'u', to: 0.93, at: 6, dur: 2.5 }, { ch: 'u', to: 0.44, at: 12, dur: 2 }, { ch: 'u', to: 0.72, at: 18, dur: 1.5 }],
    },
    {
      id: 'tally', title: 'Draw a thousand times', formula: 'sam.draw', drift: 4,
      notes: 'What does drawing look like over many tries? Here the bars start empty, and we draw again and again from the full distribution, with no cut. The white lines mark the true probabilities. After a few draws the picture is ragged. After a thousand, every bar sits close to its line. Randomness in one draw, order in many.',
      shot: { x: -0.4, y: 2.4, z: 0, r: 41, az: -13, el: 8 }, shotDur: 2.8,
      moves: [{ ch: 'strip', to: 0, at: 0, dur: 1 }, { ch: 'needle', to: 0, at: 0, dur: 0.5 }, { ch: 'p', to: 1, at: 0, dur: 0.8 }, { ch: 'counting', to: 1, at: 1, dur: 1 }, { ch: 'tally', to: 10, at: 0.5, dur: 0.1 }, { ch: 'tally', to: 1000, at: 4, dur: 18 }],
    },
    {
      id: 'seed', title: 'Another seed, another story', drift: -4,
      notes: 'The random numbers come from a generator that starts at a seed. The same seed gives the same text again, every time. A different seed gives a different text. These are three real runs of GPT-2 on our sentence, with P equal to 0.9. It is the same sentence with the same settings, and three quite different stories.',
      shot: { x: RUNS_X, y: 0, z: 0, r: 40, az: -6, el: 5 }, shotDur: 2.8,
      moves: [{ ch: 'counting', to: 0, at: 0, dur: 0.5 }, { ch: 'tally', to: 0, at: 0, dur: 0.5 }, { ch: 'runs', to: 1, at: 2, dur: 14, ease: 'linear' }],
    },
    {
      id: 'which', title: 'Which settings?', formula: 'sam.topp', drift: -5,
      notes: 'There is no best setting, it depends on the job. For code, facts and data extraction, use a low temperature: you want the most likely answer, with little variation. For stories and ideas, keep it near 1 and let top-p trim the tail. Change one setting at a time and read the results, because these knobs interact.',
      shot: { x: -0.4, y: 2.4, z: 0, r: 41, az: -13, el: 8 }, shotDur: 2.8,
      moves: [{ ch: 'runs', to: 0, at: 0, dur: 0.5 }, { ch: 'tau', to: 0.3, at: 5, dur: 3 }, { ch: 'p', to: 0.9, at: 11, dur: 1 }, { ch: 'tau', to: 1, at: 12, dur: 3 }],
    },
    {
      id: 'loop', title: 'Add the word, and start again', drift: 4,
      notes: 'Whatever is chosen goes to the end of the text, and the whole model runs again for the next word. Above is the greedy text, below a sampled one with P equal to 0.9. The sampled text has no loop and takes more surprising turns. It also wanders, and that is the price of the variety.',
      shot: { x: TEXT_X, y: -1.4, z: 0, r: 41, az: -9, el: 5 }, shotDur: 2.8,
      moves: [{ ch: 'runs', to: 0, at: 0, dur: 0.5 }, { ch: 'greedy', to: 1, at: 0, dur: 0.1 }, { ch: 'sampled', to: 1, at: 2, dur: 12, ease: 'linear' }],
    },
    {
      id: 'cost', title: 'One token at a time', drift: -4,
      notes: 'Notice what this costs. To write forty tokens, the model runs forty times. And each time it reads the whole text so far again, including all the words it has already worked through. Most of that work repeats what was done the step before.',
      shot: { x: TEXT_X, y: -0.6, z: 0, r: 40, az: -3, el: 8 }, shotDur: 12,
      moves: [],
    },
    {
      id: 'recap', title: 'From scores to a word', formula: 'sam.topp', drift: 4,
      notes: 'To sum up. The model gives a score to every token, and softmax makes probabilities. Temperature reshapes them, top-k and top-p cut the tail, and one random number picks the word. None of this changes the model, only how we read it. Next: how to avoid doing the same work again and again.',
      shot: { x: -0.4, y: 0.4, z: 0, r: 44, az: -11, el: 9 }, shotDur: 2.8,
      moves: [{ ch: 'greedy', to: 0, at: 0, dur: 0.5 }, { ch: 'sampled', to: 0, at: 0, dur: 0.5 }, { ch: 'p', to: 1, at: 0, dur: 0.8 }, { ch: 'tau', to: 0.8, at: 6, dur: 2 }, { ch: 'p', to: 0.9, at: 10, dur: 3 }, { ch: 'strip', to: 1, at: 15, dur: 2.5 }],
    },
  ],
  controls: [
    { ch: 'tau', label: 'Temperature τ', min: 0.2, max: 2, step: 0.05, from: 'cool' },
    { ch: 'k', label: `Top-k (${K_OFF} = off)`, min: 1, max: K_OFF, step: 1, from: 'topk' },
    { ch: 'p', label: 'Top-p share P', min: 0.05, max: 1, step: 0.01, from: 'topp' },
    { ch: 'u', label: 'Random number u', min: 0, max: 0.999, step: 0.001, from: 'draw' },
  ],

  async create({ root, camera }) {
    const [data, bytes] = await Promise.all([loadData<SamplingData>('sampling'), loadBytes('sampling-scores.bin')]);
    const scores = Float64Array.from(new Uint16Array(bytes), (v) => -v / 1000);
    const lime = new THREE.Color(theme.z), mute = new THREE.Color(theme.mute), white = new THREE.Color(theme.x);
    const p = new THREE.Vector3(), q = new THREE.Vector3(), a = new THREE.Vector3(), b = new THREE.Vector3(), c = new THREE.Color();
    const quiet = (text: string, h: number) => new Tag(root, [{ text, color: theme.mute, weight: 500 }], h);
    const barX = (i: number) => (i - N / 2) * PITCH + (i === REST ? 0.9 : 0);

    // --- Bars ------------------------------------------------------------------------------------------
    const bars = new Cells(root, N + 1, { text: true, shadow: true });
    const names = data.names.slice(0, N).map((t) => new Tag(root, t.trim(), 0.8));
    const restName = quiet(`${(data.vocab - N).toLocaleString('en-US')} others`, 0.72);
    const cutName = quiet('all others', 0.72);
    const prompt = new Tag(root, [{ text: `${data.prompt} `, weight: 500 }, { text: '…', color: theme.z }], 0.85);
    const setting = new Tag(root, ' ', 1.05);

    // --- The sentence where the model is sure, and many draws ---------------------------------------------
    const sureNames = data.sure.names.slice(0, N).map((t) => new Tag(root, t.trim(), 0.8));
    const surePrompt = new Tag(root, [{ text: 'The small robot climbed … the old ', weight: 500 }, { text: '…', color: theme.z }], 0.85);
    const sureRest = 1 - data.sure.p.reduce((x, y) => x + y, 0);
    const true1 = choose(scores).probs, hits: number[] = [];
    let seed = 7;
    const random = () => { // mulberry32: the same draws every time
      seed = (seed + 0x6d2b79f5) | 0;
      let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
    const trueRest = 1 - true1.slice(0, N).reduce((x, y) => x + y, 0);
    for (let i = 0; i < DRAWS; i++) hits.push(Math.min(REST, draw(true1, random())));
    const truth = new Cells(root, N + 1, { plain: true });

    // --- The draw ----------------------------------------------------------------------------------------
    const STRIP = 25, SEGMENTS = N + 1;
    const strip = new Cells(root, SEGMENTS), needle = new Cells(root, 1);
    const chosen = new Tag(root, ' ', 1.05);

    // --- Long tail -----------------------------------------------------------------------------------------
    const curve = data.curve, ridge = new Cells(root, curve.length, { plain: true, shadow: true });
    const tailX = (rank: number) => TAIL_X - 12 + Math.log10(rank) * 5.2, floor = 1e-9;
    const tailH = (v: number) => Math.max(0.03, (Math.log10(Math.max(v, floor)) - Math.log10(floor)) * 0.72);
    const posts = new Cells(root, 3, { plain: true });
    const marks = ['0.5', '0.9', '0.99'].map((s) => ({ rank: data.nucleus[s], tag: new Tag(root, [{ text: `${data.nucleus[s].toLocaleString('en-US')} tokens`, color: theme.ink }, { text: `  ${fmt(Number(s) * 100, 0)}%`, color: theme.z }], 0.72) }));
    const ranks = [1, 10, 100, 1000, 10000].map((r) => ({ r, tag: quiet(r === 1 ? 'rank 1' : r.toLocaleString('en-US'), 0.7) }));
    const levels = [0, -3, -6].map((e) => ({ e, tag: new Tag(root, [{ text: e ? '10' : '1', color: theme.mute, weight: 500 }, ...(e ? [{ text: `−${-e}`, color: theme.mute, size: 0.65, dy: -0.35, weight: 500 }] : [])], 0.75) }));

    // --- Generated text, one tag per word --------------------------------------------------------------------
    const write = (text: string, y0: number, width: number, repeat?: string) => {
      const out: Array<{ tag: Tag; x: number; y: number }> = [];
      let x = 0, y = y0;
      const put = (word: string, color: string, weight = 500) => {
        const tag = new Tag(root, [{ text: word, color, weight }], 0.86), w = tag.mesh.scale.x;
        if (x + w > width) { x = 0; y -= 1.15; }
        out.push({ tag, x, y });
        x += w + 0.1;
      };
      data.prompt.split(' ').forEach((w) => put(w, theme.mute));
      text.split(/\n+/).forEach((line, i) => {
        if (i) { x = 0; y -= 1.15; }
        const again = repeat && line.startsWith(repeat) && text.indexOf(line.slice(0, repeat.length)) < text.lastIndexOf(repeat);
        line.trim().split(' ').filter(Boolean).forEach((w, k) => put(w, again && k < repeat.split(' ').length ? theme.bad : theme.ink, 600));
      });
      return out;
    };
    const greedy = write(data.greedy, 2.7, 24, '"What are you doing here?"');
    const sampled = write(data.sampled[SAMPLE], -4.7, 24);
    const cut = (t: string) => `${t.slice(0, t.lastIndexOf(' ', 120))} …`;
    const runs = SEEDS.map((seedAt, i) => ({ words: write(cut(data.sampled[seedAt]), 4.2 - i * 4.5, 24), head: new Tag(root, [{ text: `seed ${seedAt}`, color: theme.z }], 0.9), y: 5.3 - i * 4.5 }));
    const heads = [new Tag(root, [{ text: 'greedy', color: theme.bad }], 0.95), new Tag(root, [{ text: 'sampled, P = 0.9', color: theme.z }], 0.95)];

    return (ch) => {
      const looking = (x: number) => Math.abs(ch['cam.x'] - x) < 40;
      // --- Bars -----------------------------------------------------------------------------------
      const here = looking(0);
      let changed = 0;
      if (here) {
        const k = ch.k > K_OFF - 0.5 ? scores.length : Math.round(ch.k);
        const { probs, kept } = choose(scores, { tau: ch.tau, k, p: ch.p });
        let rest = 1;
        for (let i = 0; i < N; i++) rest -= probs[i];
        if (kept <= N) rest = 0;
        const hit = Math.min(REST, draw(probs, Math.min(ch.u, 0.999999))), pointing = smooth(ch.needle);
        let from = 0;
        // The sure sentence: the bars sink flat, change meaning, and rise again.
        const sure = ch.other > 0.5, flip = Math.abs(Math.cos(Math.PI * ch.other));
        const sureCut = sure && (k < N || ch.p < 1 - sureRest);
        let keep = 0, held = 0;
        while (sureCut && keep < Math.min(N, k) && (keep === 0 || held < ch.p)) held += data.sure.p[keep++];
        const sureShown = sure ? data.sure.p.map((x, n) => (sureCut ? (n < keep ? x / held : 0) : x)) : null;
        const count = Math.round(ch.tally), tallies = new Array<number>(N + 1).fill(0);
        for (let n = 0; n < count; n++) tallies[hits[n]]++;
        const filtered = ch.k <= K_OFF - 0.5 || ch.p < 0.9995;
        for (let i = 0; i <= N; i++) {
          let v = i === REST ? rest : probs[i];
          if (sureShown) v = i === REST ? (sureCut ? 0 : sureRest) : sureShown[i];
          const real = ch.counting > 0.5 ? (i === REST ? trueRest : true1[i]) : v;
          if (ch.counting > 0.5) v = count ? tallies[i] / count : 0;
          const scoresIn = ch.raw > 0.5 && i < REST; // before softmax: scores, drawn above the smallest of the twelve
          const low = data.top[N - 1].logit, asScore = i < REST ? (data.top[i].logit - low + 0.5) * 1.7 : 0;
          const on = stagger(ch.bars, i, N + 1), h = Math.max(0.05, lerp(v * TALL, asScore, smooth(ch.raw)) * flip) * on, x = barX(i), cut = real <= 0 && ch.raw < 0.5;
          if (on < 0.002 || (i === REST && ch.raw > 0.5)) bars.hide(i);
          else {
            const picked = pointing * (i === hit ? 1 : 0);
            c.copy(i === REST ? mute : lime).lerp(white, picked * 0.7);
            const wide = i === REST ? 2.2 : 1.45;
            bars.put(i, p.set(x, h / 2, 0), IDENTITY, wide, h, 1.45, c, cut ? 0.8 : Math.max(pointing * (1 - picked) * 0.45, i === REST ? 0 : ch.other12 * 0.7), 0.88 + 0.3 * picked);
            const digits = v * 100 < 9.95 ? 1 : 0;
            bars.label(i, scoresIn ? fmt(data.top[i].logit, 1) : cut ? '0' : `${fmt(v * 100, digits)}%`, q.set(x, Math.max(h, ch.counting * real * TALL) + valueLift(camera, 1.45) - 0.02, 0), camera.quaternion, 0, flip < 0.3 ? 0 : on * (cut ? 0.35 : 1), 1.95);
          }
          const fade = on * (cut ? 0.35 : 1);
          if (i === REST) {
            const some = filtered && !sure;
            restName.place(q.set(x + 0.8, -0.75, 0.8), some ? 0 : fade * (1 - smooth(ch.raw)), camera, 'right', 28);
            cutName.place(q.set(x + 0.8, -0.75, 0.8), some ? fade : 0, camera, 'right', 28);
          }
          else {
            names[i].place(q.set(x + 0.45, -0.6, 0.8), sure ? 0 : fade, camera, 'right', 32);
            sureNames[i].place(q.set(x + 0.45, -0.6, 0.8), sure ? fade : 0, camera, 'right', 32);
          }
          // Where the draws should end up.
          if (ch.counting < 0.01) truth.hide(i); else truth.put(i, p.set(x, real * TALL, 0.76), IDENTITY, (i === REST ? 2.2 : 1.45) * ch.counting, 0.08, 0.1, white, 0, 1.2);
          // The same probabilities laid end to end.
          const s = smooth(ch.strip) * (v > 0 ? 1 : 0), len = v * STRIP;
          if (s < 0.002 || len < 0.02) strip.hide(i);
          else {
            const x0 = -STRIP / 2 + from * STRIP + len / 2;
            p.set(x, h / 2, 0).lerp(q.set(x0, -4, 1), smooth(ch.strip));
            strip.put(i, p, IDENTITY, lerp(1.4, Math.max(0.03, len - 0.06), s), lerp(h, 1.1, s), lerp(1.4, 1, s), i === REST ? c.copy(mute) : c.set(tokenHues[i % tokenHues.length]), pointing * (i === hit ? 0 : 0.45), 0.85 + 0.35 * pointing * (i === hit ? 1 : 0));
          }
          from += v;
        }
        const nx = -STRIP / 2 + ch.u * STRIP;
        if (pointing < 0.01) needle.hide(0); else needle.put(0, p.set(nx, -3.1, 1.1), IDENTITY, 0.14, 1.5 * pointing, 0.14, white, 0, 1.3);
        if (pointing > 0) chosen.set([{ text: `u = ${fmt(ch.u)}`, color: theme.mute, font: fonts.mono, weight: 500, size: 0.8 }, { text: '   → ', color: theme.mute, size: 0.8 }, { text: hit === REST ? (data.names[draw(probs, ch.u)] ?? 'a rare token').trim() : data.names[hit].trim(), color: theme.z }]);
        chosen.place(p.set(STRIP / 2, -5.5, 1), pointing, camera, 'right');
        const keptNow = sureShown ? sureShown.filter((x) => x > 0).length : kept;
        const parts: Array<[boolean, string]> = [[ch.counting > 0.5, `${count.toLocaleString('en-US')} draws`], [Math.abs(ch.tau - 1) > 0.004, `τ = ${fmt(ch.tau)}`], [ch.k <= K_OFF - 0.5, `k = ${Math.round(ch.k)}`], [ch.p < 0.9995, `P = ${fmt(ch.p)}   ${keptNow.toLocaleString('en-US')} ${keptNow === 1 ? 'token' : 'tokens'}`]];
        // How far the settings are from "nothing changed": fades the prompt out and the settings in.
        changed = smooth(Math.abs(ch.tau - 1) * 8 + (K_OFF - ch.k) / 2 + (1 - ch.p) * 40 + ch.counting);
        const active = parts.filter(([on]) => on).map(([, t]) => t).join('   ');
        if (active) setting.set([{ text: active, font: fonts.mono, weight: 500 }]);
        setting.place(p.set(barX(REST) + 0.6, 9.2, 0), active ? changed * (1 - pointing) : 0, camera, 'right');
      } else {
        for (let i = 0; i <= N; i++) { bars.hide(i); strip.hide(i); truth.hide(i); names[i]?.place(p, 0, camera); sureNames[i]?.place(p, 0, camera); }
        needle.hide(0);
        for (const t of [restName, cutName, setting, chosen]) t.place(p, 0, camera);
      }
      bars.commit(); strip.commit(); needle.commit(); truth.commit();
      const flip = Math.abs(Math.cos(Math.PI * ch.other));
      prompt.place(p.set(barX(2) - 0.5, 6.4, 0), here && ch.other <= 0.5 ? smooth(ch.prompt) * flip : 0, camera, 'left');
      surePrompt.place(p.set(barX(2) - 0.5, 6.4, 0), here && ch.other > 0.5 ? flip : 0, camera, 'left');

      // --- Long tail ---------------------------------------------------------------------------------
      const atTail = looking(TAIL_X), half = data.nucleus['0.5'], ninety = data.nucleus['0.9'];
      curve.forEach((d, i) => {
        const on = atTail ? stagger(ch.tail, i, curve.length, 0.7) : 0;
        if (on < 0.002) { ridge.hide(i); return; }
        const x0 = tailX(d.rank), x1 = tailX(curve[i + 1]?.rank ?? data.vocab * 1.1), h = tailH(d.p) * on;
        ridge.put(i, p.set((x0 + x1) / 2, h / 2, 0), IDENTITY, Math.max(0.05, x1 - x0 - 0.03), h, 2.6, lime, d.rank <= half ? 0 : d.rank <= ninety ? 0.4 : 0.72, 0.95);
      });
      ridge.commit();
      marks.forEach((m, i) => {
        const on = atTail ? stagger(ch.marks, i, marks.length) : 0, x = tailX(m.rank + 1);
        posts.line(i, a.set(x, 0, 1.4).clone(), b.set(x, 7.1 - i * 1.25, 1.4).clone(), 0.07, white, on);
        m.tag.place(p.set(x + 0.25, 6.9 - i * 1.25, 1.4), on, camera, 'left');
      });
      posts.commit();
      ranks.forEach(({ r, tag }) => tag.place(p.set(tailX(r) + 0.3, -0.8, 1.4), atTail ? smooth(ch.tail * 3) : 0, camera));
      levels.forEach(({ e, tag }) => tag.place(p.set(tailX(1) - 0.5, tailH(10 ** e), 1.3), atTail ? smooth(ch.tail * 3) : 0, camera, 'right'));

      // --- Text ----------------------------------------------------------------------------------------
      const atText = looking(TEXT_X);
      // Along the camera's own axes, so the words keep their spacing on a tilted view.
      const onPage = (x: number, y: number) => p.set(TEXT_X, 0, 0).addScaledVector(a.setFromMatrixColumn(camera.matrixWorld, 0), x - 10.5).addScaledVector(a.setFromMatrixColumn(camera.matrixWorld, 1), y);
      const show = (words: typeof greedy, amount: number) => {
        const given = data.prompt.split(' ').length;
        words.forEach((w, i) => w.tag.place(onPage(w.x, w.y), !atText ? 0 : i < given ? smooth(amount * 12) : smooth(amount * (words.length - given) * 1.02 - (i - given)), camera, 'left'));
      };
      show(greedy, ch.greedy); show(sampled, ch.sampled);
      const atRuns = looking(RUNS_X), given = data.prompt.split(' ').length;
      const onRuns = (x: number, y: number) => p.set(RUNS_X, 0, 0).addScaledVector(a.setFromMatrixColumn(camera.matrixWorld, 0), x - 10.5).addScaledVector(a.setFromMatrixColumn(camera.matrixWorld, 1), y);
      runs.forEach((run, r) => {
        const amount = stagger(ch.runs, r, runs.length, 0.6);
        run.words.forEach((w, i) => w.tag.place(onRuns(w.x, w.y), !atRuns ? 0 : i < given ? smooth(amount * 12) : smooth(amount * (run.words.length - given) * 1.02 - (i - given)), camera, 'left'));
        run.head.place(onRuns(0, run.y), atRuns ? smooth(amount * 8) : 0, camera, 'left');
      });
      heads[0].place(onPage(0, 4.1), atText ? smooth(ch.sampled * 12) : 0, camera, 'left');
      heads[1].place(onPage(0, -3.3), atText ? smooth(ch.sampled * 12) : 0, camera, 'left');
    };
  },
};
