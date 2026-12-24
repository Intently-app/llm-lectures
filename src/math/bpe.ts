/** Byte-pair encoding on a small corpus: the training loop, in full. */
export interface Word { text: string; count: number }
export interface Round {
  /** Current symbols of each word. */
  words: string[][];
  /** Every neighbouring pair with how often it occurs, most common first. */
  pairs: Array<{ a: string; b: string; count: number }>;
}

/** The example from the paper that brought BPE to language models (Sennrich et al., 2016). */
export const corpus: Word[] = [{ text: 'low', count: 5 }, { text: 'lower', count: 2 }, { text: 'newest', count: 6 }, { text: 'widest', count: 3 }];

function countPairs(words: string[][], counts: number[]) {
  const seen = new Map<string, { a: string; b: string; count: number }>();
  words.forEach((w, n) => {
    for (let i = 0; i + 1 < w.length; i++) {
      const key = `${w[i]} ${w[i + 1]}`;
      const p = seen.get(key) ?? { a: w[i], b: w[i + 1], count: 0 };
      p.count += counts[n];
      seen.set(key, p);
    }
  });
  return [...seen.values()].sort((x, y) => y.count - x.count); // stable: the first pair seen wins a tie
}

export function merge(word: string[], a: string, b: string): string[] {
  const out: string[] = [];
  for (let i = 0; i < word.length; i++) {
    if (word[i] === a && word[i + 1] === b) { out.push(a + b); i++; } else out.push(word[i]);
  }
  return out;
}

/** rounds[0] is the start; rounds[n] follows the n-th merge, which is rounds[n − 1].pairs[0]. */
export function train(words: Word[], merges: number): Round[] {
  const counts = words.map((w) => w.count);
  let now = words.map((w) => [...w.text]);
  const rounds: Round[] = [{ words: now, pairs: countPairs(now, counts) }];
  for (let r = 0; r < merges; r++) {
    const { a, b } = rounds[r].pairs[0];
    now = now.map((w) => merge(w, a, b));
    rounds.push({ words: now, pairs: countPairs(now, counts) });
  }
  return rounds;
}
