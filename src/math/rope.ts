/** Rotary position embedding: each pair of dimensions turns by position × its own angle. */

/** θᵢ = base^(−2i/d), one per pair of dimensions. */
export const thetas = (d: number, base = 10000): number[] => Array.from({ length: d / 2 }, (_, i) => base ** ((-2 * i) / d));

export const rotate = ([x, y]: [number, number], angle: number): [number, number] =>
  [x * Math.cos(angle) - y * Math.sin(angle), x * Math.sin(angle) + y * Math.cos(angle)];

/** Tokens for one full turn. */
export const period = (theta: number) => (2 * Math.PI) / theta;

/** Score between two equal vectors `distance` tokens apart, as a share of the score at distance 0. */
export const selfScore = (distance: number, th: number[]) => th.reduce((s, t) => s + Math.cos(distance * t), 0) / th.length;
