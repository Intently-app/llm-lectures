/** Choosing the next token: the filters and the draw, as a language model runtime applies them. */

export interface Choice {
  /** Probabilities after the filters; 0 for a token that was cut. */
  probs: Float64Array;
  /** How many tokens are left. They are always the first ones, because scores are sorted. */
  kept: number;
}

/** Temperature, then top-k, then top-p. `scores` must be sorted from high to low. */
export function choose(scores: ArrayLike<number>, { tau = 1, k = scores.length, p = 1 } = {}): Choice {
  const n = scores.length, probs = new Float64Array(n), inK = Math.max(1, Math.min(n, Math.floor(k)));
  let total = 0;
  for (let i = 0; i < inK; i++) total += probs[i] = Math.exp((scores[i] - scores[0]) / tau);
  // Top-p keeps the smallest set whose total reaches p, so the token that crosses the line stays in.
  let kept = 0, sum = 0;
  while (kept < inK && (kept === 0 || sum < p * total * (1 - 1e-12))) sum += probs[kept++];
  for (let i = 0; i < n; i++) probs[i] = i < kept ? probs[i] / sum : 0;
  return { probs, kept };
}

/** The token that a random number u in [0, 1) lands on. */
export function draw(probs: ArrayLike<number>, u: number): number {
  let sum = 0;
  for (let i = 0; i < probs.length; i++) { sum += probs[i]; if (u < sum) return i; }
  return probs.length - 1;
}
