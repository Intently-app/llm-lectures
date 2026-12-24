import { expect, it } from 'vitest';
import { Timeline, type Step } from '../src/engine/timeline.ts';

const shot = { x: 0, y: 0, z: 0, r: 10, az: 0, el: 0 };
const steps: Step[] = [
  { id: 'a', title: '', notes: '', moves: [{ ch: 'p', to: 1, dur: 2 }, { ch: 'p', to: 0, at: 1, dur: 1 }] },
  { id: 'b', title: '', notes: '', shot: { ...shot, r: 20 }, moves: [{ ch: 'q', to: 5, dur: 0 }] },
];

it('gives the same picture for a time, whatever was asked before', () => {
  const t = new Timeline(steps, { p: 0, q: 0 }, shot);
  const forward = Array.from({ length: 50 }, (_, i) => t.at((i / 49) * t.duration));
  const backward = Array.from({ length: 50 }, (_, i) => t.at(((49 - i) / 49) * t.duration)).reverse();
  expect(backward).toEqual(forward);
});
it('never jumps when one move interrupts another', () => {
  const t = new Timeline(steps, { p: 0, q: 0 }, shot);
  expect(Math.abs(t.at(1).p - t.at(0.9999).p)).toBeLessThan(0.01);
});
it('names the step and channel when a lesson has a typo', () => {
  expect(() => new Timeline([{ id: 'a', title: '', notes: '', moves: [{ ch: 'oops', to: 1 }] }], {}, shot)).toThrow(/"a".*"oops"/);
});

it('turns the camera for the rest of a step, without changing how long it lasts', () => {
  const shot = { x: 0, y: 0, z: 0, r: 10, az: 10, el: 0 };
  const step = { id: 'a', title: 'a', notes: 'word '.repeat(140), shot: { ...shot, az: 20 }, shotDur: 2 };
  const t = new Timeline([{ ...step, drift: 6 }, { id: 'b', title: 'b', notes: '' }], {}, shot);
  expect(t.duration).toBe(new Timeline([step, { id: 'b', title: 'b', notes: '' }], {}, shot).duration);
  expect(t.at(2)['cam.az']).toBe(20); // arrived
  expect(t.at(31)['cam.az']).toBeCloseTo(23);
  expect(t.at(t.spans[0].end)['cam.az']).toBe(26);
  expect(t.at(t.duration)['cam.az']).toBe(26); // the next step, with no shot, stays there
});
