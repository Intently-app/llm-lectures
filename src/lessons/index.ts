import type { Lesson } from '../engine/lesson.ts';
import { startOnMap } from '../parts/startOnMap.ts';

interface Entry { n: number; id: string; title: string; load: () => Promise<Lesson> }

/** The series, in order: the way a token travels through the model. Each lecture loads only when it is opened.
 *  Every lecture about a part of the model starts on the map: the whole model, with its own part lit. */
export const lessons: Entry[] = [
  { n: 0, id: 'overview', title: 'Inside a language model', load: async () => (await import('./overview/index.ts')).overview },
  { n: 1, id: 'history', title: 'Before the transformer', load: async () => (await import('./history/index.ts')).historyLesson },
  { n: 2, id: 'tokens', title: 'From text to tokens', load: async () => startOnMap((await import('./tokens/index.ts')).tokensLesson, 'tokens',
    'This is the model from the overview, and today we are at the very start of it: text goes in, and tokens come out. Everything behind it stays dark for now. Let us take the text apart.') },
  { n: 3, id: 'embeddings', title: 'Embeddings and position', load: async () => startOnMap((await import('./embeddings/index.ts')).embeddingsLesson, 'embeddings',
    'We have the tokens and their numbers. Now we are at the second part: the violet table, which gives each token its vector, and the thin cyan strips, which carry its position. After this, words are points in space.') },
  { n: 4, id: 'attention', title: 'Attention, from the inside', load: async () => startOnMap((await import('./attention/index.ts')).attention, 'attention',
    'Now we are inside the first block, at the staircase. Every token has a vector, but no token knows about the others yet. This is the part that connects them. We build it with a small example, small enough to check every number by hand.') },
  { n: 5, id: 'softmax', title: 'Inside softmax', load: async () => startOnMap((await import('./softmax/index.ts')).softmaxLesson, 'softmax',
    'We are still in the attention part, at the funnels in front of the staircase. Last time we used softmax and moved on. Today we stop and look inside. Every block has these funnels, and one more stands at the far right, just before the next word.') },
  { n: 6, id: 'heads', title: 'Many heads, in the real GPT-2', load: async () => startOnMap((await import('./heads/index.ts')).heads, 'heads',
    'This is our map, and today we stay at the staircase. The front card is the first of twelve, one behind the other. Each is called a head. Let us take the pack apart with the real GPT-2.') },
  { n: 7, id: 'mlp', title: 'The MLP and the residual stream', load: async () => startOnMap((await import('./mlp/index.ts')).mlpLesson, 'mlp',
    'We leave attention and move on to the second half of the block: the small violet networks, one on each line. And we finally look at the lines themselves, which run through the whole model.') },
  { n: 8, id: 'sampling', title: 'Choosing the next word', load: async () => startOnMap((await import('./sampling/index.ts')).samplingLesson, 'next',
    'We are at the far right, at the end of the model. All twelve blocks have done their work. What is left is one choice: which word comes next?') },
  { n: 9, id: 'cache', title: 'Why generation is fast: the KV cache', load: async () => startOnMap((await import('./cache/index.ts')).cacheLesson, 'cache',
    'The last part is easy to miss: the racks under the attention cards, with a blue and a pink drawer for each token. The model works without them, but far more slowly. Let us see why.') },
  { n: 10, id: 'frontier', title: 'Cheaper attention', load: async () => startOnMap((await import('./frontier/index.ts')).cheaperLesson, 'cache',
    'We have been through every part of the model. Now, before we finish, the two places where attention costs the most: the staircase, where the scores are computed, and the racks below it, where keys and values are kept.') },
  { n: 11, id: 'encoder', title: 'Encoder and decoder', load: async () => startOnMap((await import('./encoder/index.ts')).encoderLesson, 'attention',
    'This is the model we have taken apart, part by part. Now, one thing it leaves out. The first transformer had a second half that this model does not have. To see the whole picture, we start again from the attention staircase.') },
  { n: 12, id: 'moe', title: 'Mixture of experts', load: async () => startOnMap((await import('./moe/index.ts')).moeLesson, 'mlp',
    'Back on the map, at the small violet networks. These are the MLPs, and they are the heaviest part of the whole model. Many open models you can download today replace each of them with something cleverer. Let us see what.') },
];

/** For whoever builds lectures: opens by address (?lesson=parts), not listed in the menu. */
export const extras: Entry[] = [
  { n: 99, id: 'parts', title: 'The parts', load: async () => (await import('../parts/sheet.ts')).sheet },
];
