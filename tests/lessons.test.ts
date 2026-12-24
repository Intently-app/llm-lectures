import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { Timeline } from '../src/engine/timeline.ts';
import { formulas } from '../src/lessons/formulas.ts';
import { lessons } from '../src/lessons/index.ts';

describe.each(lessons)('lesson $id', (entry) => {
  it('is wired up correctly', async () => {
    const l = await entry.load();
    expect(l.id).toBe(entry.id);
    expect(l.title).toBe(entry.title);
    const ids = l.steps.map((s) => s.id);
    expect(new Set(ids).size).toBe(ids.length);
    new Timeline(l.steps, l.channels, l.firstShot); // throws on unknown channels
    for (const s of l.steps) {
      if (s.formula) expect(formulas, s.id).toHaveProperty([s.formula]);
      expect(s.notes.length, `${s.id} has notes`).toBeGreaterThan(20);
    }
    for (const c of l.controls ?? []) {
      expect(l.channels).toHaveProperty(c.ch);
      if (c.from) expect(ids).toContain(c.from);
    }
  });
});

describe('GPT-2 data', () => {
  const d = JSON.parse(readFileSync('public/data/gpt2-repeat.json', 'utf8'));
  const T = d.tokens.length;
  it('has causal rows that sum to 1', () => {
    for (const layer of d.attention) for (const head of layer) head.forEach((r: number[], i: number) => {
      expect(Math.abs(r.reduce((a, b) => a + b, 0) - 1)).toBeLessThan(0.002); // rounded to 4 decimals
      expect(Math.max(0, ...r.slice(i + 1))).toBe(0);
    });
  });
  it('supports what the narration says', () => {
    const prev = d.attention[4][11], ind = d.attention[5][5];
    for (let t = 1; t < T; t++) expect(prev[t][t - 1]).toBeGreaterThan(0.95);
    expect(d.tokens[ind[T - 1].indexOf(Math.max(...ind[T - 1]))]).toBe(' tower');
    expect(d.next[0]).toMatchObject({ token: ' tower' });
    expect(d.next[0].p).toBeCloseTo(0.961, 2);
  });
});
