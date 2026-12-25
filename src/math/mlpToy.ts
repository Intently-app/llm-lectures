/** A small MLP worked by hand in lecture 7: 3 numbers in, 6 neurons, 3 out. The weights are chosen by hand and the biases left at zero. */
import { gelu } from './linalg.ts';

export const X = [1, -1, 2];
/** One row per neuron: what it reads. */
export const READ = [[1, 0, 0.5], [-1, 1, -0.5], [0, -1.5, 0], [0.5, 1, -1], [-1, 0, -0.5], [0, 2, -1]];
/** One row per neuron: what it writes. */
export const WRITE = [[0.5, 1, 0], [1, -1, 0.5], [1, 0, -1], [0, 0.5, 1], [-0.5, 1, 0], [1, 1, 1]];

export const pre = READ.map((w) => w.reduce((s, v, i) => s + v * X[i], 0));
export const act = pre.map(gelu);
export const out = [0, 1, 2].map((j) => act.reduce((s, a, n) => s + a * WRITE[n][j], 0));
