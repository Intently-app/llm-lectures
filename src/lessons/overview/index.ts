import * as THREE from 'three';
import type { Lesson } from '../../engine/lesson.ts';
import { Tag } from '../../engine/text.ts';
import { lerp, smooth, stagger } from '../../engine/timeline.ts';
import { theme } from '../../engine/theme.ts';
import { softmax } from '../../math/linalg.ts';
import { AttentionNet, type NetState } from '../../parts/AttentionNet.ts';
import { AT, laneY, Machine, WHOLE, type MachineData } from '../../parts/Machine.ts';
import { MlpView } from '../../parts/MlpView.ts';
import { SoftmaxView } from '../../parts/SoftmaxView.ts';
import { loadData } from '../data.ts';

// A part is taken out of the model and held this far in front of it for a closer look.
const Z = AT.front, NET_X = AT.attention - 0.4, SOFT_X = AT.softmax + 3, MLP_X = AT.mlp - 3;

export const overview: Lesson = {
  id: 'overview',
  title: 'Inside a language model',
  summary: 'One flight through a whole GPT-2, from text to the next word, and the plan for the series.',
  channels: { goals: 0, shares: 0, road: 0, legend: 0, hiMlp: 0, hiEmb: 0, hiAtt: 0, hiSoft: 0, hiRack: 0, words: 0, ask: 0, stack: 0, build: 0, ids: 0, emb: 0, pos: 0, tour: 0, net: 0, close: 0, soft: 0, fan: 0, mlp: 0, open: 0, flow: 0, next: 0, loop: 0, cached: 0, map: 0 },
  firstShot: { x: AT.words + 1.6, y: 0, z: 0, r: 48, az: -10, el: 7 },
  steps: [
    {
      id: 'question', drift: 14, title: 'What comes next?',
      notes: 'Welcome. This series explains how a large language model works, from the inside. Everything such a model does comes down to one question: given this text, what is the next word? Chat, code, translation: all of it is this question, asked again and again.',
      moves: [{ ch: 'words', to: 1, at: 0.4, dur: 2.6, ease: 'linear' }, { ch: 'ask', to: 1, at: 3.2, dur: 0.8 }],
      hold: 2,
    },
    {
      id: 'road', drift: -14, title: 'How we got here', 
      notes: 'People have tried to answer that question for a long time: by counting which word follows which, by sliding small windows over the text, and with networks that read one word at a time. Each hit a wall. The design that got past them is called the transformer, and it is what today\'s models are built from. That story is lecture 1.',
      shot: { x: AT.words + 1.6, y: -1.5, z: 0, r: 50, az: -4, el: 9 }, shotDur: 3,
      moves: [{ ch: 'road', to: 4, at: 4, dur: 10, ease: 'linear' }],
    },
    {
      id: 'machine', drift: 14, title: 'The machine that answers',
      notes: 'This is the whole of GPT-2 small: 124 million learned numbers. It is from 2019 and small by today\'s standards, but it is open, so we can look at every number. Newer models follow the same plan with a few changed parts, and we will point those out. We fly through it once. The number in the title is the lecture that opens that part.',
      shot: WHOLE, shotDur: 4,
      moves: [{ ch: 'flow', to: 0, at: 8.8, dur: 0.1 }, { ch: 'flow', to: 1, at: 9, dur: 14, ease: 'linear' }, { ch: 'road', to: 0, dur: 0.5 }, { ch: 'ask', to: 0, dur: 0.6 }, { ch: 'stack', to: 1, at: 0.3, dur: 1.8 }, { ch: 'build', to: 1, at: 1.4, dur: 3.6, ease: 'linear' }],
      hold: 2,
    },
    {
      id: 'path', drift: -14, title: 'One word, start to finish', 
      notes: 'Before we open anything, follow the path once. Text comes in on the left and is cut into tokens. Each token gets a vector. The vectors pass through twelve blocks, one after another, and each block changes them a little. At the far right, the last vector is turned into a guess for the next word. Then it starts again.',
      shot: { ...WHOLE, az: -18, el: 12 }, shotDur: 3,
      moves: [{ ch: 'ask', to: 0, at: 0, dur: 0.3 }, { ch: 'flow', to: 0, at: 0, dur: 0.1 }, { ch: 'flow', to: 1, at: 10, dur: 11, ease: 'linear' }],
    },
    {
      id: 'numbers', drift: 14, title: 'Where the numbers are', 
      notes: 'Where are those 124 million numbers? Almost half sit in the violet networks, the MLPs. About three in ten are in the table that turns each token into a vector. Less than a quarter are in attention, the part everyone talks about. None of them was written by a person. All of them were learned from text.',
      shot: { ...WHOLE, az: -6, el: 8 }, shotDur: 3,
      moves: [{ ch: 'shares', to: 1, at: 0, dur: 0.3 }, { ch: 'hiMlp', to: 1, at: 2.4, dur: 0.8 }, { ch: 'hiMlp', to: 0, at: 5.8, dur: 0.5 }, { ch: 'hiEmb', to: 1, at: 6.3, dur: 0.8 }, { ch: 'hiEmb', to: 0, at: 12, dur: 0.6 }, { ch: 'hiAtt', to: 1, at: 12.8, dur: 0.8 }, { ch: 'hiAtt', to: 0, at: 21, dur: 1 }],
    },
    {
      id: 'tokens', drift: -14, title: 'Lecture 2: text becomes numbers',
      notes: 'The model cannot read letters. A tokenizer cuts the text into pieces and gives each piece a fixed number. We will see how those pieces are found, and why spelling and arithmetic are hard for these models.',
      shot: { x: -44.4, y: 0, z: 0, r: 30, az: -12, el: 7 }, shotDur: 3,
      moves: [{ ch: 'ids', to: 1, at: 2, dur: 2, ease: 'linear' }],
      hold: 2,
    },
    {
      id: 'embeddings', drift: 14, title: 'Lecture 3: numbers become vectors',
      notes: 'The violet column is a table with one row of learned values for every token. The number picks a row, and the row is a vector: similar words get similar vectors. Then the position is mixed in, in cyan, because the next part would not know the order otherwise. We will look at the way GPT-2 does it and at RoPE, which most newer models use.',
      shot: { x: -36.4, y: 0, z: 0, r: 40, az: -16, el: 9 }, shotDur: 2.4,
      moves: [{ ch: 'emb', to: 1, at: 1.6, dur: 2.4, ease: 'linear' }, { ch: 'pos', to: 1, at: 4.4, dur: 2 }],
      hold: 2,
    },
    {
      id: 'order', drift: -8, title: 'Order has to be added', 
      notes: 'One thing to notice before the blocks. The transformer looks at all words at once, so attention by itself has almost no sense of order. The cyan strips are added to give it one. Each position has its own pattern of numbers. Watch them join the word vectors.',
      shot: { x: -37.5, y: 0.2, z: 0, r: 37, az: -18, el: 10 }, shotDur: 3,
      moves: [{ ch: 'shares', to: 0, at: 0, dur: 0.3 }, { ch: 'pos', to: 0, at: 0, dur: 0.8 }, { ch: 'pos', to: 1, at: 6, dur: 7, ease: 'linear' }, { ch: 'pos', to: 0, at: 16, dur: 1 }, { ch: 'pos', to: 1, at: 18, dur: 6, ease: 'linear' }],
    },
    {
      id: 'block', drift: 14, title: 'One block of the transformer',
      notes: 'Now the transformer itself. It is built from blocks, and we have opened the first one. The lines run straight through it. Twice, a branch leaves them, does some work, and its result is added back at the rings. First branch: a small step called norm keeps the numbers in range, then queries, keys and values, the softmax funnels and the attention staircase. Second branch: norm again, and the MLP, one violet network for each token.',
      shot: { x: -16.4, y: 0.6, z: 0, r: 50, az: -14, el: 9 }, shotDur: 2.8,
      moves: [{ ch: 'tour', to: 1, at: 2.4, dur: 13, ease: 'linear' }],
      hold: 1.5,
    },
    {
      id: 'attention', drift: -14, title: 'Lecture 4: tokens look at each other',
      notes: 'The heart of the model. Each token asks a question along its row, and every earlier token offers an answer down its column. That is why it is a staircase: nobody can look ahead. Where they cross, a number says how much this token matters. These are real numbers from the first block. Read the last row: "old" gives 41% of its attention to "the", the word before it. We will build this from queries, keys and values, number by number.',
      shot: { x: NET_X - 1.8, y: 0, z: Z, r: 31, az: -16, el: 4 }, shotDur: 2.8,
      moves: [{ ch: 'net', to: 1, at: 0.8, dur: 2.2 }, { ch: 'close', to: 1, at: 5, dur: 1.8 }],
      hold: 2,
    },
    {
      id: 'clever', drift: 10, title: 'Why attention is the clever part', 
      notes: 'This is what makes the same word mean different things. Take bank in: he sat on the river bank, and in: he put money in the bank. Both start from the same row of the token table. Attention lets the earlier words pour information into it, so that after a few blocks the two are different. Every staircase you see is doing that, on whatever it has been given.',
      shot: { x: NET_X - 1.2, y: 1.1, z: Z, r: 35, az: -12, el: 10 }, shotDur: 4,
      moves: [],
    },
    {
      id: 'softmax', drift: -14, title: 'Lecture 5: scores become shares',
      notes: 'How do we get those shares? A query and a key give a raw score, and it can be any number, also below zero. These are the six real scores behind that last row. The funnel is softmax: uneven scores go in, and shares that add up to 100% come out. It appears again at the very end of the model. Temperature, masking and many training problems all come from this one small function, so it gets its own lecture.',
      shot: { x: SOFT_X - 1.6, y: 0.2, z: Z, r: 36, az: -13, el: 5 }, shotDur: 2.6,
      moves: [{ ch: 'net', to: 0, dur: 1.4 }, { ch: 'close', to: 0, dur: 1 }, { ch: 'soft', to: 1, at: 1.2, dur: 6, ease: 'linear' }],
      hold: 2,
    },
    {
      id: 'heads', drift: 14, title: 'Lecture 6: many heads at once',
      notes: 'One staircase is not enough. Every block has a pack of twelve, called heads, and they work side by side. These are the twelve heads of the first block on our sentence. Four of them mostly look at the token itself; the others spread out in different ways. In that lecture we look at all 144 heads of the model and find two with a job we can name.',
      shot: { x: NET_X - 0.6, y: 0.9, z: Z, r: 44, az: -14, el: 4 }, shotDur: 2.6,
      moves: [{ ch: 'flow', to: 0, at: 9.8, dur: 0.1 }, { ch: 'flow', to: 1, at: 10, dur: 16, ease: 'linear' }, { ch: 'soft', to: 0, dur: 1 }, { ch: 'fan', to: 1, at: 1, dur: 3 }],
      hold: 2,
    },
    {
      id: 'mlp', drift: -14, title: 'Lecture 7: each token thinks alone',
      notes: 'The second half of the block is the MLP. Here no token sees another: one small network per line. It widens the vector from 768 to 3,072 numbers, called neurons, and narrows it again. We open it: these are the first 40 neurons for each token, and only a few light up. Almost half of all parameters are in this part.',
      shot: { x: MLP_X - 1.4, y: 0, z: Z, r: 38, az: -16, el: 5 }, shotDur: 2.4,
      moves: [{ ch: 'fan', to: 0, dur: 1.4 }, { ch: 'mlp', to: 1, at: 1, dur: 1.8 }, { ch: 'open', to: 1, at: 2.8, dur: 3 }],
      hold: 2,
    },
    {
      id: 'depth', drift: 14, title: 'The same block, twelve times',
      notes: 'Behind the open block stand eleven more: the same staircase, the same networks, but different learned numbers. Each one adds a little to the vectors that pass through. The lines themselves are called the residual stream, and they are also part of lecture 7.',
      shot: { x: 1.6, y: 0, z: 0, r: 76, az: -20, el: 11 }, shotDur: 2.8,
      moves: [{ ch: 'flow', to: 0, at: 0, dur: 0.1 }, { ch: 'open', to: 0, dur: 1 }, { ch: 'mlp', to: 0, at: 0.6, dur: 1.2 }, { ch: 'flow', to: 1, at: 2.4, dur: 6, ease: 'linear' }],
      hold: 1.5,
    },
    {
      id: 'training', drift: -14, title: 'How the numbers were found', 
      notes: 'How did the numbers get their values? By training. The model is shown a huge amount of text, guesses the next word, and every number is nudged so that the right word becomes a little more likely. The guess flows forwards, the correction flows back. How to train a large model is not part of this series: we look at the finished one.',
      shot: { x: 1.6, y: 0, z: 0, r: 76, az: -8, el: 14 }, shotDur: 4,
      moves: [{ ch: 'flow', to: 0, at: 0, dur: 0.1 }, { ch: 'flow', to: 1, at: 2, dur: 7, ease: 'linear' }, { ch: 'flow', to: 0, at: 12, dur: 7, ease: 'linear' }],
    },
    {
      id: 'chat', drift: 14, title: 'From this to a chatbot', 
      notes: 'A chat assistant is this same kind of machine, much larger, with a second round of training that teaches it to follow instructions and to answer politely. Underneath, it still does one thing: it guesses the next token, adds it, and guesses again. So almost everything in this series applies to it too.',
      shot: { x: 1.6, y: 0, z: 0, r: 94, az: 6, el: 10 }, shotDur: 4,
      moves: [{ ch: 'flow', to: 0, at: 4.8, dur: 0.1 }, { ch: 'flow', to: 1, at: 5, dur: 14, ease: 'linear' }],
    },
    {
      id: 'next', drift: -14, title: 'Lecture 8: choose the next word',
      notes: 'At the end we meet two shapes again. The last vector is compared with every row of the violet table, and the softmax funnel turns the 50,257 scores into shares. These are the real top six: ladder, stairs, wooden, building. Notice how close they are. The model does not know the answer, it has a spread of answers, and choosing one is a topic of its own.',
      shot: { x: 38.4, y: 0, z: 0, r: 37, az: -13, el: 7 }, shotDur: 2.6,
      moves: [{ ch: 'next', to: 1, at: 1.6, dur: 2.6, ease: 'linear' }],
      hold: 2,
    },
    {
      id: 'loop', drift: -8, title: 'Lecture 9: again, but faster',
      notes: 'The chosen word goes to the end of the text, and the machine starts again. One word, one run. Doing all the work again each time would be very slow. So below each attention stands a rack, the KV cache: every token leaves its key and its value in a drawer, blue and pink, and they are never computed again. It is why a chat model can answer you quickly, and one reason why it needs so much memory.',
      shot: { ...WHOLE, r: WHOLE.r * 1.1 }, shotDur: 3,
      moves: [{ ch: 'flow', to: 0, at: 9.8, dur: 0.1 }, { ch: 'flow', to: 1, at: 10, dur: 18, ease: 'linear' }, { ch: 'loop', to: 1, at: 2, dur: 3.4, ease: 'linear' }, { ch: 'cached', to: 1, at: 5, dur: 2.6, ease: 'linear' }],
      hold: 2,
    },
    {
      id: 'colours', drift: -14, title: 'What the colours mean', 
      notes: 'Colours mean the same thing in every lecture. Amber is a query, a question. Blue is a key and pink is a value, the offer and the content. Mint is attention, how much one word looks at another. Cyan is position, violet is a learned weight, and lime is a result. When a colour appears in a formula, it is the same thing as the block.',
      shot: { ...WHOLE, az: -10, el: 8, r: WHOLE.r * 1.08 }, shotDur: 3,
      moves: [{ ch: 'flow', to: 0, at: 18.8, dur: 0.1 }, { ch: 'flow', to: 1, at: 19, dur: 8, ease: 'linear' }, { ch: 'legend', to: 7, at: 2, dur: 16, ease: 'linear' }],
    },
    {
      id: 'shapes', drift: 14, title: 'What the shapes mean', 
      notes: 'Shapes mean the same too. The stepped card is attention: each word can see itself and the words before it. The funnel is softmax, many scores in, shares out. The violet network is the MLP, wide in the middle. The drawers are the cache, where keys and values are kept. You will meet each of them up close.',
      shot: { ...WHOLE, az: -16, el: 10 }, shotDur: 3,
      moves: [{ ch: 'legend', to: 0, at: 0, dur: 0.5 }, { ch: 'hiAtt', to: 1, at: 2, dur: 1 }, { ch: 'hiAtt', to: 0, at: 8, dur: 0.8 }, { ch: 'hiSoft', to: 1, at: 8.4, dur: 1 }, { ch: 'hiSoft', to: 0, at: 12, dur: 0.8 }, { ch: 'hiMlp', to: 1, at: 12.4, dur: 1 }, { ch: 'hiMlp', to: 0, at: 16, dur: 0.8 }, { ch: 'hiRack', to: 1, at: 16.4, dur: 1 }, { ch: 'hiRack', to: 0, at: 21, dur: 1 }],
    },
    {
      id: 'goals', drift: 5, title: 'What you will be able to do',
      notes: 'By the end you should be able to follow one word through the whole model, work out attention by hand on a small example, say where the parameters and the memory go, and explain why newer models change some parts. You need to know what a vector and a matrix product are. Everything else we build on the way, and you can watch one lecture at a time.',
      shot: { ...WHOLE, az: -4, el: 9, r: WHOLE.r * 1.08 }, shotDur: 3,
      moves: [{ ch: 'legend', to: 0, at: 0, dur: 0.5 }, { ch: 'goals', to: 4, at: 2, dur: 16, ease: 'linear' }],
    },
    {
      id: 'map', drift: -14, title: 'The plan',
      notes: 'This is our map. Eight parts, a lecture for each, after one on what came before the transformer, and before two more: making attention cheaper, and the encoder. What you see here is the decoder-only design, the one behind GPT; the last lecture shows the other half. Remember the shapes: the staircase, the funnel, the network, the rack. They look the same in every lecture, and each of those eight starts on this map, so you always know where you are. Let us start with what came before.',
      moves: [{ ch: 'flow', to: 0, at: 8.8, dur: 0.1 }, { ch: 'flow', to: 1, at: 9, dur: 18, ease: 'linear' }, { ch: 'map', to: 1, at: 0.3, dur: 4, ease: 'linear' }],
      hold: 4,
    },
  ],

  async create({ root, camera }) {
    const data = await loadData<MachineData>('overview');
    const machine = new Machine(root, data), { names } = machine, T = names.length;
    const heads = data.attention[data.layer], H = heads.length;
    const nets = new AttentionNet(root, H, T, { text: true });
    const rowNames = names.map((n) => new Tag(root, n, 0.72)), colNames = names.map((n) => new Tag(root, n, 0.72));
    const soft = new SoftmaxView(root, names), shares = softmax(data.scores);
    const mlp = new MlpView(root, names, data.neurons[0].length);
    const p = new THREE.Vector3(), home = machine.headNet;
    const tag = (text: string, color: string, h: number) => new Tag(root, [{ text, color }], h);
    const road = ['counting words', 'sliding windows', 'one word at a time', 'the transformer'].map((t, i) => tag(t, i === 3 ? theme.z : theme.mute, 1.3));
    const legend = ([['query', theme.q], ['key', theme.k], ['value', theme.v], ['attention', theme.s], ['position', theme.p], ['learned weight', theme.w], ['result', theme.z]] as const).map(([t, c]) => tag(`■ ${t}`, c, 3.3));
    const goals = ['follow one word through the model', 'work out attention by hand', 'say where parameters and memory go', 'explain what newer models change'].map((t) => tag(t, theme.z, 3.4));
    const shareNames = [tag('MLP 46%', theme.w, 3.8), tag('token table 31%', theme.w, 3.8), tag('attention 23%', theme.s, 3.8)];

    return (ch) => {
      const net = smooth(ch.net), fan = smooth(ch.fan), out = Math.max(net, fan) >= 0.002, // the front card is either in the model or held up
         close = smooth(ch.close), held = smooth(ch.mlp), softOn = smooth(ch.soft * 4);
      // Lighting one kind of part dims all the others.
      const dim = Math.max(ch.hiMlp, ch.hiEmb, ch.hiAtt, ch.hiSoft, ch.hiRack), rest = lerp(1, 0.14, dim), up = (v: number) => lerp(rest, 1, v);
      machine.update({
        lit: dim > 0.001 ? { mlp: up(ch.hiMlp), embeddings: up(ch.hiEmb), tokens: up(0), attention: up(ch.hiAtt), heads: up(ch.hiAtt), softmax: up(ch.hiSoft), next: up(0), cache: up(ch.hiRack) } : undefined,
        words: ch.words, ask: ch.ask, stack: ch.stack, build: ch.build, ids: ch.ids, emb: ch.emb, pos: ch.pos, tour: ch.tour, flow: ch.flow,
        next: ch.next, loop: ch.loop, cached: ch.cached, map: ch.map, rest,
        back: Math.max(net, fan, held, softOn), netOut: out ? 1 : 0,
      }, camera);

      // --- Attention: the front head on its own, or all twelve side by side ------------------------------
      for (let h = 0; h < H; h++) {
        const front = h === data.head;
        if (front ? !out : fan < 0.002) { nets.hide(h); continue; }
        const go = front ? Math.max(net, fan) : stagger(ch.fan, h, H, 0.3), wide = lerp(1.32, 0.66, fan);
        const x = lerp(NET_X, NET_X + ((h % 4) - 1.5) * 5.1, fan), y = lerp(0, (1 - Math.floor(h / 4)) * 4.4, fan);
        const s: NetState = {
          x: lerp(home.x, x, go), y: lerp(home.y, y, go), z: lerp(home.z, Z, go), dx: lerp(home.dx, wide, go), dy: lerp(home.dy, wide, go),
          show: front ? 1 : smooth(go * 3), weave: lerp(1, 0, Math.max(close, smooth(fan * 2))), numbers: close * (1 - smooth(fan * 5)),
        };
        nets.put(h, heads[h], s);
      }
      nets.commit();
      const atWords = Math.abs(ch['cam.x'] - AT.words) < 12 ? 1 : 0;
      road.forEach((t, i) => t.place(p.set(AT.words + 1.6, -6.2 - i * 1.5, 0), atWords * smooth(ch.road - i), camera));
      legend.forEach((t, i) => t.place(p.set([-49, -32, -16, 0.5, 18, 38, 57][i], -19, 0), smooth(ch.legend - i), camera));
      goals.forEach((t, i) => t.place(p.set(i % 2 ? 30 : -30, -18 - Math.floor(i / 2) * 6, 0), smooth(ch.goals - i) * (1 - smooth(ch.map * 2)), camera));
      // The share of each part is named while it is lit, in the lecture that counts the numbers.
      [ch.hiMlp, ch.hiEmb, ch.hiAtt].forEach((v, i) => shareNames[i].place(p.set([AT.mlp, -40, AT.attention][i], -16, 0), smooth(v) * ch.shares, camera));
      const alone = smooth(net * 3 - 2) * (1 - smooth(fan * 5));
      rowNames.forEach((t, i) => t.place(p.set(NET_X - 4.4, (2.5 - i) * 1.32, Z), alone, camera, 'right'));
      colNames.forEach((t, j) => t.place(p.set(NET_X + (j - 2.5) * 1.32 + 0.3, -4.55, Z), alone, camera, 'right', 38));

      soft.update(data.scores, shares, { x: SOFT_X, y: 0.2, z: Z }, ch.soft, camera);
      mlp.update(data.neurons, { x: lerp(AT.mlp, MLP_X, held), y: 0, z: lerp(AT.z, Z, held) }, (i) => laneY(i) * lerp(1, 0.94, held), ch.open, ch.mlp > 0.001 ? 1 : 0, 0.9, camera);
    };
  },
};
