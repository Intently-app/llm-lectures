export type Matrix = number[][];

export const matmul = (a: Matrix, b: Matrix): Matrix =>
  a.map((row) => b[0].map((_, j) => row.reduce((s, v, k) => s + v * b[k][j], 0)));
export const transpose = (m: Matrix): Matrix => m[0].map((_, j) => m.map((r) => r[j]));
export const maxAbs = (m: Matrix): number => Math.max(...m.flat().filter(Number.isFinite).map(Math.abs));

/** Subtracts the maximum first, as real implementations do. −Infinity gives exactly 0. */
export function softmax(x: number[], temperature = 1): number[] {
  const max = Math.max(...x);
  const e = x.map((v) => Math.exp((v - max) / temperature));
  const sum = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / sum);
}

/** ∂pᵢ/∂xⱼ = pᵢ(δᵢⱼ − pⱼ) */
export const softmaxJacobian = (p: number[]): Matrix => p.map((pi, i) => p.map((pj, j) => pi * ((i === j ? 1 : 0) - pj)));

/** The tanh form of GELU that GPT-2 uses; it follows x·Φ(x) closely. */
export const gelu = (x: number) => 0.5 * x * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (x + 0.044715 * x ** 3)));
