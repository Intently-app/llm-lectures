import type { Lesson } from '../engine/lesson.ts';

/** The series, in order: the way a token travels through the model. Each lecture loads only when it is opened. */
export const lessons: Array<{ n: number; id: string; title: string; load: () => Promise<Lesson> }> = [
  { n: 0, id: 'overview', title: 'Inside a language model', load: async () => (await import('./overview/index.ts')).overview },
  { n: 1, id: 'tokens', title: 'From text to tokens', load: async () => (await import('./tokens/index.ts')).tokensLesson },
  { n: 2, id: 'embeddings', title: 'Embeddings and position', load: async () => (await import('./embeddings/index.ts')).embeddingsLesson },
  { n: 3, id: 'attention', title: 'Attention, from the inside', load: async () => (await import('./attention/index.ts')).attention },
  { n: 4, id: 'softmax', title: 'Inside softmax', load: async () => (await import('./softmax/index.ts')).softmaxLesson },
  { n: 5, id: 'heads', title: 'Many heads, in the real GPT-2', load: async () => (await import('./heads/index.ts')).heads },
  { n: 6, id: 'mlp', title: 'The MLP and the residual stream', load: async () => (await import('./mlp/index.ts')).mlpLesson },
  { n: 7, id: 'sampling', title: 'Choosing the next word', load: async () => (await import('./sampling/index.ts')).samplingLesson },
  { n: 8, id: 'cache', title: 'Why generation is fast: the KV cache', load: async () => (await import('./cache/index.ts')).cacheLesson },
];
