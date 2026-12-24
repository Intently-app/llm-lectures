import type { Lesson } from '../engine/lesson.ts';

/** The series, in order. Each lesson loads only when it is opened. */
export const lessons: Array<{ id: string; title: string; load: () => Promise<Lesson> }> = [
  { id: 'attention', title: 'Attention, from the inside', load: async () => (await import('./attention/index.ts')).attention },
  { id: 'softmax', title: 'Inside softmax', load: async () => (await import('./softmax/index.ts')).softmaxLesson },
  { id: 'heads', title: 'Many heads, in the real GPT-2', load: async () => (await import('./heads/index.ts')).heads },
];
