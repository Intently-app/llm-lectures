/** What a head mostly does, measured on one sentence: one number per head, layer by layer. */
export function kinds(attention: number[][][][], tokens: string[]) {
  // Places where a token has appeared before: at position i, induction looks at the token after the earlier copy.
  const seen = new Map<string, number>(), pairs: Array<[number, number]> = [];
  tokens.forEach((t, i) => {
    const before = seen.get(t);
    if (before !== undefined && before + 1 < i) pairs.push([i, before + 1]);
    seen.set(t, i);
  });
  const all = attention.flat(), T = tokens.length;
  const mean = (at: Array<[number, number]>) => all.map((a) => at.reduce((sum, [i, j]) => sum + a[i][j], 0) / at.length);
  const later = Array.from({ length: T - 1 }, (_, i) => i + 1);
  return {
    first: mean(later.map((i) => [i, 0])),
    self: mean(later.map((i) => [i, i])),
    previous: mean(later.slice(1).map((i) => [i, i - 1])),
    induction: mean(pairs),
  };
}
