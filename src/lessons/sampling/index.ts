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
}

const N = 12, PITCH = 2.05, TALL = 9; // bars shown, their distance, and height for probability 1
const REST = N; // the bar for every other token
const TAIL_X = 80, TEXT_X = 160;
const K_OFF = 40;
const SAMPLE = 1; // which real sampled text to show

export const samplingLesson: Lesson = {
  id: 'sampling',
  title: 'Choosing the next word',
  summary: 'From 50,257 scores to one word: greedy, temperature, top-k, top-p and the random draw.',
  channels: { prompt: 0, bars: 0, tail: 0, marks: 0, greedy: 0, sampled: 0, tau: 1, k: K_OFF, p: 1, strip: 0, needle: 0, u: 0.05 },
  firstShot: { x: -0.4, y: 2.4, z: 0, r: 41, az: -13, el: 8 },
  steps: [
    {
      id: 'scores', title: 'A probability for every token', formula: 'sam.scores',
      notes: 'The text is "The robot opened the door and saw …". The last vector is compared with all 50,257 rows of the token table, and softmax turns the scores into probabilities. These are GPT-2\'s real top twelve. All other tokens together get 45%.',
      moves: [{ ch: 'prompt', to: 1, at: 0.2, dur: 0.8 }, { ch: 'bars', to: 1, at: 0.8, dur: 3, ease: 'linear' }],
      hold: 2,
    },
    {
      id: 'tail', title: 'The long tail', formula: 'sam.scores',
      notes: 'All 50,257 tokens from most to least likely. Both axes are logarithmic. Eight tokens hold half of the probability, but it takes 1,476 to reach 90% and 8,541 to reach 99%. Each word in the tail is very unlikely, but together they matter: one draw in ten comes from beyond rank 1,476.',
      shot: { x: TAIL_X - 1, y: 2.4, z: 0, r: 40, az: -13, el: 8 }, shotDur: 2.8,
      moves: [{ ch: 'tail', to: 1, at: 1.6, dur: 3, ease: 'linear' }, { ch: 'marks', to: 1, at: 4.6, dur: 1.8, ease: 'linear' }],
      hold: 2,
    },
    {
      id: 'greedy', title: 'Always take the best?', formula: 'sam.greedy',
      notes: 'This is called greedy decoding, and this is GPT-2\'s real output. The most likely word at each step need not give the most likely text, and small models soon walk in circles: here it asks the same question again. For a short factual answer greedy is fine; for a story it is not.',
      shot: { x: TEXT_X, y: 0, z: 0, r: 34, az: -9, el: 5 }, shotDur: 2.8,
      moves: [{ ch: 'greedy', to: 1, at: 1.6, dur: 5, ease: 'linear' }],
      hold: 2.5,
    },
    {
      id: 'temperature', title: 'Temperature', formula: 'sam.temp',
      notes: 'The same τ as in the softmax lecture, now on all 50,257 scores. At 0.5 the best word gets 50% and the tail almost disappears. At 1.5 all other words together have 88%, so almost nine draws in ten land outside these twelve words. So temperature alone is a blunt tool: more variety always brings more tail.',
      shot: { x: -0.4, y: 2.4, z: 0, r: 41, az: -13, el: 8 }, shotDur: 2.8,
      moves: [{ ch: 'tau', to: 0.5, at: 2.4, dur: 2 }, { ch: 'tau', to: 1.5, at: 5.4, dur: 3 }, { ch: 'tau', to: 1, at: 9.4, dur: 1.4 }],
      hold: 1.5,
    },
    {
      id: 'topk', title: 'Top-k: keep a fixed number', formula: 'sam.topk',
      notes: 'Keep the k best words, cut the rest, and scale what is left back up to 1. The tail is gone. But the right k depends on the sentence. Remember the text from the heads lecture, "The small robot climbed the old tower. The small robot climbed the old": there one word has 96%. Here many words are reasonable. One fixed number cannot fit both.',
      moves: [{ ch: 'k', to: 5, at: 0.8, dur: 3 }],
      hold: 2,
    },
    {
      id: 'topp', title: 'Top-p: keep a share', formula: 'sam.topp',
      notes: 'Also called nucleus sampling. Keep the smallest group of words that together reach the share P. With P = 0.5 that is eight words here. For the tower text it would be one. The cut follows how sure the model is. Values around 0.9 to 0.95 are common.',
      moves: [{ ch: 'k', to: K_OFF, at: 0, dur: 1 }, { ch: 'p', to: 0.5, at: 1.6, dur: 3.4 }],
      hold: 2,
    },
    {
      id: 'draw', title: 'Then draw', formula: 'sam.draw',
      notes: 'Lay the remaining probabilities end to end; together they have length 1. A random number between 0 and 1 points at one of them. Wide pieces are hit more often, but any piece can be hit. This is the only random step in the whole model. Fix the random seed and you get the same text again.',
      shot: { x: -0.4, y: 0.4, z: 0, r: 44, az: -11, el: 9 },
      moves: [{ ch: 'strip', to: 1, at: 0.6, dur: 1.8 }, { ch: 'needle', to: 1, at: 2.4, dur: 0.6 }, { ch: 'u', to: 0.93, at: 3.2, dur: 1.8 }, { ch: 'u', to: 0.44, at: 6, dur: 1.4 }, { ch: 'u', to: 0.72, at: 8.4, dur: 1.2 }],
      hold: 2,
    },
    {
      id: 'loop', title: 'Add the word, and start again',
      notes: 'The chosen token goes to the end of the text, and the whole model runs again for the next one. Above, greedy. Below, a real sampled text with P = 0.9: no loop, and more surprising. The model writes one token at a time. Running everything again sounds wasteful. The last lecture fixes that.',
      shot: { x: TEXT_X, y: -1.4, z: 0, r: 41, az: -9, el: 5 }, shotDur: 2.8,
      moves: [{ ch: 'sampled', to: 1, at: 1.8, dur: 6, ease: 'linear' }],
      hold: 3,
    },
  ],
  controls: [
    { ch: 'tau', label: 'Temperature τ', min: 0.2, max: 2, step: 0.05, from: 'temperature' },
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
    const prompt = new Tag(root, [{ text: `${data.prompt} `, weight: 500 }, { text: '…', color: theme.z }], 0.85);
    const setting = new Tag(root, ' ', 1.05);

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
        for (let i = 0; i <= N; i++) {
          const on = stagger(ch.bars, i, N + 1), v = i === REST ? rest : probs[i], h = Math.max(0.05, v * TALL) * on, x = barX(i), cut = v <= 0;
          if (on < 0.002) bars.hide(i);
          else {
            const picked = pointing * (i === hit ? 1 : 0);
            c.copy(i === REST ? mute : lime).lerp(white, picked * 0.7);
            const wide = i === REST ? 2.2 : 1.45;
            bars.put(i, p.set(x, h / 2, 0), IDENTITY, wide, h, 1.45, c, cut ? 0.8 : pointing * (1 - picked) * 0.45, 0.88 + 0.3 * picked);
            const digits = v * 100 < 9.95 ? 1 : 0;
            bars.label(i, cut ? '0' : `${fmt(v * 100, digits)}%`, q.set(x, h + valueLift(camera, 1.45) - 0.02, 0), camera.quaternion, 0, on * (cut ? 0.35 : 1), 1.95);
          }
          const fade = on * (cut ? 0.35 : 1);
          if (i === REST) restName.place(q.set(x + 0.8, -0.75, 0.8), fade, camera, 'right', 28);
          else names[i].place(q.set(x + 0.45, -0.6, 0.8), fade, camera, 'right', 32);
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
        const parts: Array<[boolean, string]> = [[Math.abs(ch.tau - 1) > 0.004, `τ = ${fmt(ch.tau)}`], [ch.k <= K_OFF - 0.5, `k = ${Math.round(ch.k)}`], [ch.p < 0.9995, `P = ${fmt(ch.p)}   ${kept.toLocaleString('en-US')} ${kept === 1 ? 'token' : 'tokens'}`]];
        // How far the settings are from "nothing changed": fades the prompt out and the settings in.
        changed = smooth(Math.abs(ch.tau - 1) * 8 + (K_OFF - ch.k) / 2 + (1 - ch.p) * 40);
        const active = parts.filter(([on]) => on).map(([, t]) => t).join('   ');
        if (active) setting.set([{ text: active, font: fonts.mono, weight: 500 }]);
        setting.place(p.set(barX(REST) - 2.1, 7.6, 0), active ? changed * (1 - pointing) : 0, camera, 'right');
      } else {
        for (let i = 0; i <= N; i++) { bars.hide(i); strip.hide(i); names[i]?.place(p, 0, camera); }
        needle.hide(0);
        for (const t of [restName, setting, chosen]) t.place(p, 0, camera);
      }
      bars.commit(); strip.commit(); needle.commit();
      prompt.place(p.set(barX(0) - 0.7, 6, 0), here ? smooth(ch.prompt) * (1 - changed) : 0, camera, 'left');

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
      heads[0].place(onPage(0, 4.1), atText ? smooth(ch.sampled * 12) : 0, camera, 'left');
      heads[1].place(onPage(0, -3.3), atText ? smooth(ch.sampled * 12) : 0, camera, 'left');
    };
  },
};
