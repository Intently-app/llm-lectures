/** The small worked examples of lecture 1: a memory of one number, then gates, then looking back. Weights are chosen by hand so the numbers stay readable. */
import { softmax } from './linalg.ts';

/** How much of its old memory the small recurrent cell carries over. */
export const KEEP = 0.6;
/** What each word adds. Only "robot" matters; the rest barely register. */
export const STORY = [
  { word: 'robot', x: 1 }, { word: 'that', x: 0 }, { word: 'we', x: 0 }, { word: 'saw', x: 0 }, { word: 'near', x: 0 }, { word: 'the', x: 0 }, { word: 'door', x: 0 },
];

/** h_t = tanh(w·h_{t−1} + x_t): the memory after each word. */
export function recurrent(xs: number[], w = KEEP): number[] {
  let h = 0;
  return xs.map((x) => (h = Math.tanh(w * h + x)));
}

/** How much a change in the first memory still moves each later one: the product of w·(1 − h²) along the way. */
export function carried(hs: number[], w = KEEP): number[] {
  let g = 1;
  return hs.map((h, i) => (i === 0 ? 1 : (g *= w * (1 - h * h))));
}

export interface Gates { forget: number; write: number; read: number }
/** An ordinary word: keep nearly everything, write nearly nothing. */
export const QUIET: Gates = { forget: 0.99, write: 0.02, read: 0.5 };
/** A word that replaces what was remembered. */
export const NEWS: Gates = { forget: 0.1, write: 0.9, read: 0.9 };

/** c_t = f·c_{t−1} + i·g and h_t = o·tanh(c_t). */
export function lstm(c: number, g: number, gates: Gates) {
  const cell = gates.forget * c + gates.write * g;
  return { kept: gates.forget * c, written: gates.write * g, cell, out: gates.read * Math.tanh(cell) };
}

/** The memory of "robot" after each word when every later word is a quiet one. */
export function held(words: number, first = recurrent([1])[0], g = 0): number[] {
  const out = [first];
  for (let i = 1; i < words; i++) out.push(lstm(out[i - 1], g, QUIET).cell);
  return out;
}

/** Looking back: the source words' states, and what the translator asks for while writing "small". */
export const SOURCE_STATES: Array<[number, number]> = [[0.1, 0.1], [0.2, 2], [2, 0.3], [0.9, 0.8]]; // le, petit, robot, monte: (thing, size)
export const ASK: [number, number] = [0.2, 2]; // "something about size"

export function lookBack(ask = ASK, states = SOURCE_STATES) {
  const scores = states.map((s) => s[0] * ask[0] + s[1] * ask[1]);
  const weights = softmax(scores);
  const mix = [0, 1].map((k) => states.reduce((sum, s, i) => sum + weights[i] * s[k], 0));
  return { scores, weights, mix };
}
