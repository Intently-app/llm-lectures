import * as THREE from 'three';
import type { Lesson } from '../../engine/lesson.ts';
import { fmt, Tag } from '../../engine/text.ts';
import { theme, tokenHues } from '../../engine/theme.ts';
import { lerp, smooth, stagger } from '../../engine/timeline.ts';
import { softmax as softmaxOf, softmaxJacobian } from '../../math/linalg.ts';
import { attend, tokens } from '../../math/toy.ts';
import { funnel } from '../../parts/shapes.ts';
import { Cells, IDENTITY, valueLift } from '../../objects/Cells.ts';

/** The scores of "it" from the attention lecture, after dividing by √dₖ. */
const row = attend().scaled[tokens.indexOf('it')];
const N = row.length;
const PITCH = 2.55, WIDTH = 1.45;
const RAW = 1.15, EXP = 0.42, PROB = 6.2; // units of height per 1.0 of score, of eˣ, and of probability
const CURVE = { x: 11.6, scale: 2, from: -1.4, to: 3 };
const TOWER_X = 9;
const SCORES_X = -14.5; // the row of scores beside the probabilities
const ROWS = 30, ROW_Z = 0.78, LAND_Z = -3.2;
const landTau = (r: number) => 10 ** (-1 + (2 * r) / (ROWS - 1));
const JAC = { x: 14.8, pitch: 1.75, scale: 14 };

export const softmaxLesson: Lesson = {
  id: 'softmax',
  title: 'Inside softmax',
  summary: 'From raw scores to probabilities, then temperature, masking, overflow and why gradients vanish.',
  channels: {
    in: 0, goal: 0, naive: 0, exp: 0, curve: 0, stack: 0, norm: 0, prob: 0, logits: 0, c: 0, tau: 1, m: 0, land: 0, jac: 0,
    ...Object.fromEntries(row.map((v, i) => [`x${i}`, v])),
  },
  firstShot: { x: 0, y: 0.9, z: 0, r: 27, az: -14, el: 9 },
  steps: [
    {
      id: 'scores', title: 'Five scores in, five probabilities out', formula: 'soft.goal',
      notes: 'These are the scores of "it" from the attention lecture. They can be any real number: two of them are negative. We want positive numbers that sum to 1 and keep the order. That is what the funnel does: five scores go in, and out comes one column, cut into five shares. Now we look at what happens in between.',
      shot: { x: 4.6, y: 1.2, z: 0, r: 38, az: -14, el: 9 },
      moves: [{ ch: 'in', to: 1, at: 0.2, dur: 1.8, ease: 'linear' }, { ch: 'goal', to: 1, at: 2.4, dur: 2.6, ease: 'linear' }],
      hold: 2,
    },
    {
      id: 'naive', title: 'Why not just divide by the sum?', formula: 'soft.naive',
      notes: 'Negative scores give negative "probabilities". And if the scores happened to sum to zero we would divide by zero. We need a function that makes everything positive first.',
      shot: { x: 0, y: 1, z: 0, r: 27, az: -8, el: 6 },
      moves: [{ ch: 'goal', to: 0, dur: 1 }, { ch: 'naive', to: 1, at: 0.8, dur: 1.6 }],
      hold: 2,
    },
    {
      id: 'exp', title: 'The exponential makes everything positive', formula: 'soft.exp',
      notes: 'Each score is a point on the horizontal axis; its height on the curve is the new bar. Even negative scores land above zero. Differences between scores become ratios: one point more is about 2.7 times more.',
      shot: { x: 5.6, y: 2.9, z: 0, r: 39, az: -8, el: 8 }, shotDur: 2.2,
      moves: [{ ch: 'naive', to: 0, dur: 1 }, { ch: 'curve', to: 1, at: 1, dur: 1.4 }, { ch: 'exp', to: 1, at: 2.4, dur: 4.6, ease: 'linear' }],
      hold: 2,
    },
    {
      id: 'sum', title: 'Add them up', formula: 'soft.sum',
      notes: 'Stack the bars. The height of the tower is the denominator, often called Z, the partition function. It is the only place where the scores affect one another.',
      shot: { x: 3.2, y: 4.4, z: 0, r: 36, az: -10, el: 8 }, shotDur: 2.2,
      moves: [{ ch: 'curve', to: 0, dur: 0.8 }, { ch: 'stack', to: 1, at: 0.8, dur: 3, ease: 'linear' }],
    },
    {
      id: 'normalise', title: 'Call that total 1', formula: 'soft.full',
      notes: 'Dividing by the sum rescales the whole tower to height 1. Every bar shrinks by the same factor, so their ratios do not change.',
      shot: { x: 4.4, y: 2.6, z: 0, r: 29, az: -10, el: 8 }, shotDur: 2.8,
      moves: [{ ch: 'norm', to: 1, at: 0.1, dur: 1.8 }],
    },
    {
      id: 'probabilities', title: 'Probabilities', formula: 'soft.full',
      notes: '0.66 on "robot": the same number we saw in the attention matrix. The name softmax is a little misleading; it is a soft version of arg max.',
      shot: { x: 0, y: 1.9, z: 0, r: 27, az: -14, el: 11 },
      moves: [{ ch: 'prob', to: 1, at: 0.2, dur: 2.4, ease: 'linear' }],
    },
    {
      id: 'shift', title: 'Only differences matter', formula: 'soft.shift',
      notes: 'Add 3 to every score: the row on the left climbs, the probabilities do not move. That is why real code subtracts the maximum first. In float32, e to the power 89 already overflows; after the subtraction the largest exponent is 0.',
      shot: { x: -7, y: 2.4, z: 0, r: 41, az: -6, el: 11 }, shotDur: 2.2,
      moves: [{ ch: 'logits', to: 1, at: 0.3, dur: 1.2 }, { ch: 'c', to: 3, at: 2.2, dur: 2.6 }],
      hold: 2,
    },
    {
      id: 'temperature', title: 'Temperature', formula: 'soft.temp',
      notes: 'Divide the scores by τ before the softmax. Below 1 the winner takes more; above 1 the distribution flattens. The √dₖ in attention is exactly this, fixed at one value. Use the slider to play with it live.',
      shot: { x: 0, y: 2.4, z: 0, r: 30, az: -14, el: 11 }, shotDur: 2.2,
      moves: [{ ch: 'logits', to: 0, dur: 0.8 }, { ch: 'c', to: 0, at: 0.8, dur: 0 }, { ch: 'tau', to: 0.25, at: 1, dur: 2 }, { ch: 'tau', to: 5, at: 4, dur: 3 }, { ch: 'tau', to: 1, at: 7.8, dur: 1.6 }],
    },
    {
      id: 'landscape', title: 'From arg max to uniform', formula: 'soft.temp',
      notes: 'Every row is the same five scores at a different temperature, from 0.1 in front to 10 at the back. In front one bar takes everything, which is arg max. At the back all five approach 1/5.',
      shot: { x: -1.5, y: 0.2, z: -10.5, r: 50, az: 36, el: 24 }, shotDur: 3,
      moves: [{ ch: 'land', to: 1, at: 0.6, dur: 3, ease: 'linear' }, { ch: 'tau', to: 0.1, at: 4, dur: 1.4 }, { ch: 'tau', to: 10, at: 5.8, dur: 4 }, { ch: 'tau', to: 1, at: 10.4, dur: 1.6 }],
    },
    {
      id: 'masking', title: 'Masking means minus infinity', formula: 'soft.mask',
      notes: 'As if the last two tokens were in the future. Their exponential is exactly 0, so they get no probability and no gradient, and the rest still sums to 1. Zeroing after the softmax would break that sum.',
      shot: { x: -7, y: 2.2, z: 0, r: 41, az: -6, el: 11 }, shotDur: 2.4,
      moves: [{ ch: 'land', to: 0, dur: 0.9 }, { ch: 'logits', to: 1, at: 1.2, dur: 1 }, { ch: 'm', to: 1, at: 2.8, dur: 1.8 }],
      hold: 2,
    },
    {
      id: 'saturation', title: 'Large scores kill the gradient', formula: 'soft.jac',
      notes: 'The 5×5 grid is the Jacobian: how each probability reacts to each score. As the scores grow (here by lowering τ), the output becomes one-hot and the whole grid goes flat: no gradient reaches Q and K. This is why attention divides by √dₖ.',
      shot: { x: 7, y: 0.9, z: 0, r: 45, az: -12, el: 27 }, shotDur: 2.6,
      moves: [
        { ch: 'm', to: 0, dur: 0.8 }, { ch: 'logits', to: 0, dur: 0.8 }, { ch: 'jac', to: 1, at: 1.2, dur: 1.8, ease: 'linear' },
        { ch: 'tau', to: 0.12, at: 4.2, dur: 4 },
      ],
      hold: 2,
    },
  ],
  controls: [
    { ch: 'tau', label: 'Temperature τ', min: 0.1, max: 10, step: 0.05, from: 'probabilities' },
    { ch: 'c', label: 'Add to every score', min: -3, max: 5, step: 0.1, from: 'shift' },
    ...tokens.map((t, i) => ({ ch: `x${i}`, label: `Score of “${t}”`, min: -3, max: 4, step: 0.05, from: 'scores' })),
  ],

  create({ root, camera }) {
    const hues = tokenHues.map((h) => new THREE.Color(h));
    const bad = new THREE.Color(theme.bad), mute = new THREE.Color(theme.mute), mint = new THREE.Color(theme.s);
    const c = new THREE.Color(), p = new THREE.Vector3(), q = new THREE.Vector3();

    const floor = new THREE.Mesh(new THREE.PlaneGeometry(400, 400), new THREE.ShadowMaterial({ opacity: 0.45, depthWrite: false }));
    floor.rotation.x = -Math.PI / 2;
    floor.receiveShadow = true;
    root.add(floor);

    const bars = new Cells(root, N, { text: true, shadow: true });
    const cone = new Cells(root, 1, { shape: funnel(), shadow: true }), goal = new Cells(root, N, { shadow: true });
    const back = new Cells(root, N, { text: true, shadow: true });
    const land = new Cells(root, N * ROWS, { plain: true, shadow: true });
    const jac = new Cells(root, N * N, { text: true, shadow: true });
    const lines = new Cells(root, 2 + N * 3, { plain: true });
    const names = tokens.map((t, i) => new Tag(root, [{ text: t, color: tokenHues[i] }], 0.72));
    const scoreNames = tokens.map((t, i) => new Tag(root, [{ text: t, color: tokenHues[i] }], 0.72));
    const jacRows = tokens.map((t, i) => new Tag(root, [{ text: 'p ', color: theme.mute, size: 0.85 }, { text: t, color: tokenHues[i] }], 0.62));
    const jacCols = tokens.map((t, i) => new Tag(root, [{ text: 'x ', color: theme.mute, size: 0.85 }, { text: t, color: tokenHues[i] }], 0.62));
    const total = new Tag(root, 'Σ', 0.85);
    const curveName = new Tag(root, [{ text: 'eˣ' }], 1.1), scoreAxis = new Tag(root, [{ text: 'score x', color: theme.mute, weight: 500 }], 0.7);
    const rowName = new Tag(root, [{ text: 'scores in', color: theme.mute, weight: 500 }], 0.7);
    const outName = new Tag(root, [{ text: 'probabilities out', color: theme.mute, weight: 500 }], 0.7);
    const tauNow = new Tag(root, 'τ', 0.95);
    const tauMarks = [0.1, 1, 10].map((t) => ({ t, tag: new Tag(root, [{ text: `τ = ${t}`, color: theme.mute }], 0.95) }));
    const jacName = new Tag(root, 'J', 0.85);

    class ExpCurve extends THREE.Curve<THREE.Vector3> {
      override getPoint(t: number, o = new THREE.Vector3()) {
        const x = lerp(CURVE.from, CURVE.to, t);
        return o.set(CURVE.x + x * CURVE.scale, Math.exp(x) * EXP, 0);
      }
    }
    const tube = new THREE.TubeGeometry(new ExpCurve(), 160, 0.055, 10);
    const curve = new THREE.Mesh(tube, new THREE.MeshBasicMaterial({ color: theme.ink }));
    root.add(curve);

    const place = (i: number) => (i - (N - 1) / 2) * PITCH;
    const box = (cells: Cells, i: number, x: number, z: number, y0: number, h: number, color: THREE.Color, w = WIDTH, dim = 0, gain = 1, d = w) =>
      cells.put(i, p.set(x, y0 + h / 2, z), IDENTITY, w, Math.max(Math.abs(h), 0.035), d, color, dim, gain);

    return (ch) => {
      const x = row.map((_, i) => ch[`x${i}`]);
      const sumX = x.reduce((a, b) => a + b, 0);
      const e = x.map(Math.exp), sumE = e.reduce((a, b) => a + b, 0);
      const hidden = (i: number) => (i >= N - 2 ? ch.m : 0);
      // x + ln(1 − m) runs smoothly from the score down to −∞.
      const probs = (tau: number) => softmaxOf(x.map((v, i) => v + tau * Math.log(1 - hidden(i))), tau);
      const pr = probs(ch.tau);
      const lift = valueLift(camera, WIDTH);
      let below = 0;
      const share = x.map((v) => v / sumX), naive = smooth(ch.naive);
      // All names stand on one line, low enough for the longest bar that hangs below zero.
      const lowest = Math.min(0, ...x.map((v, i) => lerp(v * RAW, share[i] * PROB, naive) * (1 - stagger(ch.exp, i, N, 0.72))));
      const nameY = lowest < -0.02 ? lowest - 1.3 : -0.6;

      for (let i = 0; i < N; i++) {
        const grow = stagger(ch.in, i, N), ex = stagger(ch.exp, i, N, 0.72), st = stagger(ch.stack, i, N), un = stagger(ch.prob, i, N);
        const unitH = lerp(EXP, PROB / sumE, smooth(ch.norm));
        const own = lerp(lerp(x[i] * RAW, share[i] * PROB, naive), e[i] * EXP, ex);
        let h = lerp(own, e[i] * unitH, st), y0 = below * unitH * st, bx = lerp(place(i), TOWER_X, st);
        below += e[i];
        h = lerp(h, pr[i] * PROB, un) * grow; y0 = lerp(y0, 0, un); bx = lerp(bx, place(i), un);
        const travel = Math.sin(Math.PI * st) * 1.2 + Math.sin(Math.PI * un) * 1.2; // pass in front, not through
        const wrong = share[i] < 0 ? naive * (1 - ex) : 0;
        box(bars, i, bx, travel, y0, h, c.copy(hues[i]).lerp(bad, wrong * 0.8));

        const text = un > 0.5 ? fmt(pr[i]) : ch.norm > 0.5 ? fmt(e[i] / sumE) : ex > 0.5 ? fmt(e[i]) : naive > 0.5 ? fmt(share[i]) : fmt(x[i]);
        const stacked = st * (1 - un);
        const still = 1 - Math.sin(Math.PI * stacked); // no text while the bar is flying
        const above = q.set(bx, y0 + (h >= 0 ? h + lift : h - 0.5), travel);
        // In the tower the values stand beside the segments; very thin segments would overlap.
        if (stacked > 0.01) above.lerp(new THREE.Vector3(bx + 2.1, y0 + h / 2, travel), smooth(stacked));
        const thin = stacked > 0.5 && Math.abs(h) < 0.55 ? 0 : 1;
        bars.label(i, text, above, camera.quaternion, 0, grow * thin * still, 1.7);
        // In the tower the names stand on its other side.
        q.set(place(i), nameY, 1).lerp(new THREE.Vector3(bx - 2.4, y0 + h / 2, travel), smooth(stacked));
        names[i].place(q, grow * thin * still, camera);
      }
      bars.commit();

      total.set(ch.norm > 0.5 ? '1.00' : `Σ = ${fmt(sumE)}`);
      total.place(q.set(TOWER_X, sumE * lerp(EXP, PROB / sumE, smooth(ch.norm)) + 0.75, 0), smooth(ch.stack * 4 - 3) * (1 - smooth(ch.prob * 3)), camera);

      // --- The goal: the funnel from the map, and what has to come out of it. ---------------------
      const fn = smooth(ch.goal * 2.5);
      if (fn < 0.002) cone.hide(0); else cone.put(0, p.set(10, 2.4, 0), IDENTITY, 3.4 * fn, 4.6 * fn, 4.6 * fn, mint, 0, 0.85);
      let level = 0;
      for (let i = 0; i < N; i++) {
        const out = stagger(ch.goal * 1.6 - 0.6, i, N), part = pr[i] * 4.8;
        if (out < 0.002) goal.hide(i); else goal.put(i, p.set(lerp(11.4, 14.6, out), lerp(2.4, level + part / 2, out), 0), IDENTITY, 1.5 * out, Math.max(0.03, part - 0.04) * out, 1.5 * out, hues[i]);
        level += part;
      }
      cone.commit(); goal.commit();

      // --- The curve: each score is looked up on the same height scale as the bars. ------------
      const cu = smooth(ch.curve);
      tube.setDrawRange(0, Math.floor((tube.index!.count / 60) * cu) * 60);
      curve.visible = cu > 0.001;
      const ends = [CURVE.x + CURVE.from * CURVE.scale, CURVE.x + CURVE.to * CURVE.scale];
      lines.put(0, p.set((ends[0] + ends[1]) / 2, 0, 0), IDENTITY, (ends[1] - ends[0]) * cu, 0.05, 0.05, mute);
      lines.put(1, p.set(CURVE.x, (4.5 * cu) / 1, 0), IDENTITY, 0.05, 9 * cu, 0.05, mute, 0.4);
      for (let i = 0; i < N; i++) {
        const ex = stagger(ch.exp, i, N, 0.72) * (ch.curve > 0 ? 1 : 0), on = cu * smooth(ex * 6);
        const px = CURVE.x + x[i] * CURVE.scale, top = Math.min(e[i], Math.exp(CURVE.to)) * EXP * smooth(ex);
        const s = 0.34 * on;
        lines.put(2 + i * 3, p.set(px, top, 0), IDENTITY, s, s, s, hues[i], 0, 1.4);
        lines.put(3 + i * 3, p.set(px, top / 2, 0), IDENTITY, 0.05 * on, top, 0.05 * on, hues[i]);
        const reach = Math.sin(Math.PI * Math.min(ex, 0.999)) * on, bx = place(i) + WIDTH / 2; // only while this bar is moving
        lines.put(4 + i * 3, p.set((px + bx) / 2, top, 0), IDENTITY, px - bx, 0.045 * reach, 0.045 * reach, hues[i], 0, 1.2);
      }
      lines.commit();
      curveName.place(q.set(ends[1] - 1.2, 8.9, 0), cu, camera);
      scoreAxis.place(q.set(ends[1] - 1, -0.7, 0), cu, camera);

      // --- The scores beside the probabilities, for shifting and masking. ------------------------
      for (let i = 0; i < N; i++) {
        const on = stagger(ch.logits, i, N), m = hidden(i), v = x[i] + ch.c;
        box(back, i, SCORES_X + place(i), 0, 0, v * RAW * on * (1 - m), hues[i], WIDTH * on);
        back.label(i, m > 0.5 ? '−∞' : fmt(v), q.set(SCORES_X + place(i), (v >= 0 ? v * RAW * (1 - m) + lift : v * RAW * (1 - m) - 0.5) , 0), camera.quaternion, 0, on, 1.7);
        scoreNames[i].place(q.set(SCORES_X + place(i), -1.75, 1), on, camera);
      }
      back.commit();
      rowName.place(q.set(SCORES_X, -3, 1), smooth(ch.logits), camera);
      outName.place(q.set(0, -3, 1), smooth(ch.logits), camera);

      // --- One row of bars for each temperature. ------------------------------------------------
      for (let r = 0; r < ROWS; r++) {
        const tau = landTau(r), on = stagger(ch.land, r, ROWS, 0.7);
        const here = Math.max(0, 1 - Math.abs(Math.log10(ch.tau) - Math.log10(tau)) * (ROWS - 1) / 2 / 1.1);
        const pt = on > 0.002 ? softmaxOf(x, tau) : x;
        for (let i = 0; i < N; i++) {
          const n = r * N + i;
          if (on < 0.002) land.hide(n);
          else box(land, n, place(i), LAND_Z - r * ROW_Z, 0, pt[i] * PROB * on, hues[i], WIDTH, 0.42 * (1 - here), 1 + here * 0.35, ROW_Z * 0.72);
        }
      }
      land.commit();
      for (const { t, tag } of tauMarks) tag.place(q.set(place(N - 1) + 1.6, 0.4, LAND_Z - ((Math.log10(t) + 1) / 2) * (ROWS - 1) * ROW_Z), smooth(ch.land * 3 - 2), camera, 'left');
      const tauOn = smooth(Math.abs(Math.log(ch.tau)) * 30) * smooth(ch.prob * 3 - 2);
      tauNow.set([{ text: 'τ = ', color: theme.mute }, { text: fmt(ch.tau) }]);
      if (ch.land > 0.5) q.set(place(N - 1) + 1.6, -0.6, 3.2); else q.set(place(N - 1) + 0.4, 4.6, 0);
      tauNow.place(q, tauOn, camera, 'left');

      // --- Jacobian -----------------------------------------------------------------------------
      const J = softmaxJacobian(pr);
      const jacOn = smooth(ch.jac * 3 - 2);
      for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) {
        const n = i * N + j, on = stagger(ch.jac, i + j, 2 * N, 0.6), v = J[i][j];
        if (on < 0.002) { jac.hide(n); continue; }
        const jx = JAC.x + (j - 2) * JAC.pitch, jz = (i - 2) * JAC.pitch;
        box(jac, n, jx, jz, 0, v * JAC.scale * on, v >= 0 ? mint : mute, 1.3 * on);
        jac.label(n, Math.abs(v) < 0.005 ? '' : fmt(v), q.set(jx, Math.max(0, v * JAC.scale) + valueLift(camera, 1.3) - 0.12, jz), camera.quaternion, 0, on, 1.35);
      }
      jac.commit();
      const big = Math.max(...J.flat().map(Math.abs));
      jacName.set([{ text: 'J', color: theme.s }, { text: `   largest entry ${big < 0.001 ? '< 0.001' : fmt(big, 3)}`, color: theme.mute, size: 0.8, weight: 500 }]);
      jacName.place(q.set(JAC.x, 5.4, 0), jacOn, camera);
      const edge = 2.62 * JAC.pitch;
      jacRows.forEach((t, i) => t.place(q.set(JAC.x - edge, 0, (i - 2) * JAC.pitch), jacOn, camera, 'right'));
      jacCols.forEach((t, j) => t.place(q.set(JAC.x + (j - 2) * JAC.pitch + 0.4, -0.6, edge + 1.3), jacOn, camera, 'right', 40));
    };
  },
};
