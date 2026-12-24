/** Counting language models, as lecture 1 shows them: what followed this context in the text? */

export const CORPUS = ['the old tower stood', 'the old man slept', 'the old tower fell', 'the green door opened', 'the robot saw the old tower', 'the man saw the robot'];

/** How often each word came right after `context`, most frequent first. */
export function following(context: string[], corpus = CORPUS): Array<[string, number]> {
  const counts = new Map<string, number>();
  for (const line of corpus) {
    const words = line.split(' ');
    for (let i = context.length; i < words.length; i++) {
      if (context.every((w, k) => words[i - context.length + k] === w)) counts.set(words[i], (counts.get(words[i]) ?? 0) + 1);
    }
  }
  return [...counts].sort((a, b) => b[1] - a[1]);
}

/** Tokens a stack of causal convolutions can see: each layer adds `width − 1`. */
export const reach = (layers: number, width = 3) => 1 + layers * (width - 1);
/** Layers needed to see `tokens` tokens. */
export const layersFor = (tokens: number, width = 3) => Math.ceil((tokens - 1) / (width - 1));
