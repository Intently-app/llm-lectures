import * as THREE from 'three';
import type { Lesson } from '../../engine/lesson.ts';
import { fmt, Tag } from '../../engine/text.ts';
import { fonts, theme } from '../../engine/theme.ts';
import { clamp01, smooth, stagger, type Step } from '../../engine/timeline.ts';
import { CORPUS, following, layersFor, reach } from '../../math/ngram.ts';
import { carried, held, lookBack, lstm, ASK, NEWS, QUIET, recurrent, SOURCE_STATES, STORY } from '../../math/recurrent.ts';
import { barrel, staircase, valve } from '../../parts/shapes.ts';
import { Cells, IDENTITY, valueLift } from '../../objects/Cells.ts';
import { loadData } from '../data.ts';

/** Written by tools/train_history.py. */
interface HistoryData {
  keys: number; gaps: number[];
  accuracy: { rnn: number[][]; lstm: number[][]; attention: number[][] };
  gradient: { rnn: number[]; lstm: number[] };
}

// Each part of the lecture has its own place in the scene.
const COUNT_X = 130, CNN_X = 260, RNN_X = 390, GRAD_X = 520, TASK_X = 650, GATE_X = 780, MT_X = 910, PAR_X = 1040;
const WORDS = ['The', 'small', 'robot', 'climbed', 'the', 'old'];
const GUESSES = ['tower', 'ladder', 'stairs', 'wall'];
const SOURCE = ['le', 'petit', 'robot', 'monte'], TARGET = ['the', 'small', 'robot', 'climbs'];
const VOCAB = 50257;
const ROAD_X = 1170, CALC_X = 1300, HOLD_X = 1430, SWAP_X = 1560, BOOK_X = 1690;
/** What each design could do no longer, and what fixed it. */
const ROAD: Array<[string, string, string]> = [
  ['counting', 'new words mean nothing', 'learn from vectors'],
  ['sliding windows', 'the reach is fixed', 'carry a memory'],
  ['recurrent network', 'the memory fades', 'protect it with gates'],
  ['LSTM', 'still fades, still in turn', 'look back at everything'],
  ['LSTM with attention', 'still a chain', 'drop the chain'],
  ['transformer', '', ''],
];
const two = (v: number) => v.toFixed(2).replace('-', '−');

const view = (x: number, y: number, r: number, az: number, el: number) => ({ x, y, z: 0, r, az, el });
const move = (ch: string, to: number, at = 0, dur = 1.2, linear = false) => ({ ch, to, at, dur, ...(linear ? { ease: 'linear' as const } : {}) });
const step = (i: number, id: string, title: string, formula: string, shot: ReturnType<typeof view>, moves: Step['moves'], notes: string): Step =>
  ({ id, title, ...(formula ? { formula } : {}), notes, shot, shotDur: 2.6, drift: i % 2 ? -5 : 5, moves });

const ATB = view(ROAD_X, 0.3, 40, -5, 6), ATK = view(CALC_X, 0.3, 40, -7, 8), ATH = view(HOLD_X, 0.3, 40, -7, 8), ATS = view(SWAP_X, 0.3, 38, -8, 8), ATA = view(BOOK_X, 0.3, 40, -7, 7);
const AT0 = view(0, 0.5, 40, -10, 9), ATC = view(COUNT_X, 0.5, 40, -8, 8), ATN = view(CNN_X, 0.3, 40, -12, 10), ATR = view(RNN_X, 0.3, 40, -10, 9);
const ATG = view(GRAD_X, 1, 40, -9, 9), ATT = view(TASK_X, 0.8, 40, -9, 8), ATL = view(GATE_X, 0.3, 37, -12, 11), ATM = view(MT_X, 0.3, 39, -9, 9), ATP = view(PAR_X, 0.4, 40, -11, 10);

const STEPS: Array<[string, string, string, ReturnType<typeof view>, Step['moves'], string]> = [
  ['question', 'The same question, older answers', 'old.ask', AT0, [move('words', 1, 1, 4, true), move('guess', 1, 8, 2)],
    'Before transformers, people already built language models, and they asked the same question we ask today: given the words so far, what comes next? Today we walk through those older answers. Each one fixes a problem of the one before, and each one hits a wall. Those walls are why the transformer looks the way it does.'],
  ['road', 'The road ahead', '', ATB, [move('names', 6, 1, 6, true)],
    'Here is the whole road before we walk it. Counting, then sliding windows, then recurrent networks, then a better memory called the LSTM, then attention, and finally the transformer. Each one exists because the one before it broke somewhere. So at every stop we will ask two questions: what broke, and what fixed it?'],
  ['count', 'Why not just count?', 'old.count', ATC, [move('corpus', 1, 1, 3, true)],
    'The simplest answer is to count. Take a lot of text and note which word followed which. Here the whole text is six short lines, small enough to check by eye. Real systems used billions of words, but the idea is exactly the same: no learning, only a table of counts.'],
  ['bigram', 'Count what follows', 'old.count', ATC, [move('gram', 1, 1, 2)],
    'Look at the word "the". In these six lines it is followed by "old" four times, by "robot" twice, and by "green" and "man" once each. So after "the", the model says: "old", with half of the probability. This is called a bigram model, because it works with pairs of words.'],
  ['trigram', 'Look further back', 'old.count', ATC, [move('gram', 2, 2, 1.5)],
    'To do better, use more context. After the two words "the old", only two words ever appear: "tower" three times and "man" once. The answer is much sharper. This is a trigram. In general an n-gram model looks at the last few words and nothing else.'],
  ['unseen', 'Never seen means impossible', 'old.count', ATC, [move('gram', 3, 2, 1.5), move('like', 1, 9.5, 1.5), move('like', 0, 17, 1.5)],
    'Now ask about "the blue". Our text never contains it, so every count is zero, and the model has nothing to say. It does not know that blue is a colour like green. To a counting model, each word is just a different symbol. There are tricks to smooth the zeros, but none of them brings understanding.'],
  ['explode', 'The table explodes', 'old.table', ATC, [move('explode', 1, 1.5, 4)],
    'Longer context should help, so why not look back ten words? Because the table grows out of all reason. With the 50,257 tokens of GPT-2 there are about 2.5 billion possible pairs, and over 100 trillion possible runs of three. Almost all of them never appear in any text. Counting cannot get further than a few words.'],
  ['broke1', 'What broke: counting', '', ATB, [move('broke', 1, 1.5, 1.2), move('mend', 1, 11.6, 1.2)],
    'Counting broke on anything new. It has seen the old tower, but the blue tower means nothing to it, because every word is just a different symbol. So the fix is to stop counting symbols and to turn words into vectors, lists of numbers, where similar words get similar numbers. Then a network can learn from them.'],
  ['window', 'A small window that slides', 'old.cnn', ATN, [move('field', 1, 1, 1.5), move('slide', 1, 4, 9, true)],
    'The next idea, in order of ideas and not of years, is to learn, not count. A convolutional network looks through a small window, here three words wide, and computes a new vector from them. The same small network slides along the whole sentence, so it learns once and works everywhere. Words become vectors, so similar words can behave alike.'],
  ['stack', 'Stack windows to see further', 'old.cnn', ATN, [move('slide', 0, 0, 0.6), move('layers', 4, 2, 10, true)],
    'One window sees three words. Put a second layer on top, and it sees five. A third sees seven, a fourth nine. Each layer adds two more words. All positions in a layer can be computed at the same time, which graphics processors love. This is a real strength, and it stays important.'],
  ['deep', 'Far means deep', 'old.cnn', ATN, [move('need', 1, 3, 2)],
    'But reach grows slowly. To connect two words that are a thousand tokens apart, with windows of three, you would need 500 layers. Tricks such as skipping positions make it grow faster. Still, how far the model can see is fixed when you build it, and a distant word has to travel up through many layers.'],
  ['broke2', 'What broke: windows', '', ATB, [move('broke', 2, 1.5, 1.2), move('mend', 2, 12.9, 1.2)],
    'Windows broke on distance. What they can see is fixed when they are built. A word far back is simply out of reach, unless the network is made very deep. So the next idea: do not look through a window at all. Read the text one word at a time, and carry a memory along.'],
  ['rnn', 'Read one word at a time', 'old.rnn', ATR, [move('read', 6, 2, 12, true)],
    'A recurrent neural network reads like we do, one word after another. It keeps a memory, a vector called the hidden state. For each word, one small cell takes the old state and the new word, and writes a new state. It is the same cell every time, so a sentence of any length is fine.'],
  ['memory', 'One vector holds everything', 'old.rnn', ATR, [move('focus', 1, 2, 2)],
    'Think about what this asks. Everything the network knows about the past has to fit into that one vector, and every new word writes over it. In principle it can look back forever. There is no fixed window and no table. In practice the question is how long anything survives.'],
  ['notebook', 'A notebook with one page', 'old.toy', ATK, [move('words1', 7, 1, 5, true), move('rule', 1, 20, 1.5)],
    'Picture a reader with a notebook that has only one page. After every word they must rewrite the page: a bit of what was there, plus the new word. Let us make that exact, with a memory of one single number. The 0.6 you will see is a number I picked for this example. The new memory is zero point six times the old one, plus the new word, squashed by tanh to stay between minus one and one.'],
  ['toy1', 'Write the first word', 'old.toy', ATK, [move('mem1', 1, 2.5, 2), move('mem1', 2, 11, 3)],
    'Our sentence begins with robot, the word we care about, so it writes a one. The memory becomes tanh of one, which is 0.76. Then comes the word that, which adds nothing. The old memory is multiplied by 0.6 and squashed again. It drops to 0.43. Robot is still in there, but weaker.'],
  ['toy2', 'Every word, it fades', 'old.toy', ATK, [move('mem1', 7, 2, 14, true)],
    'Keep going. We, saw, near, the, door. None of them matters much, but each one still rewrites the page. 0.25, 0.15, 0.09, 0.05, 0.03. After six ordinary words, almost nothing of robot is left. If the model now needs to say what we saw, the page cannot tell it. Nobody decided to forget. It follows from the update.'],
  ['toygrad', 'And training cannot fix it', 'old.toygrad', ATK, [move('grad1', 7, 3, 10, true), move('unit', 1, 32, 1.5)],
    'Could training repair this? Training asks: if the first memory had been a little different, how much would the last one change? The answer is the product of one factor per word, each smaller than 0.6. After six words, about three percent gets through. After twenty words, about three parts in a hundred thousand. There is almost nothing left to learn from. Why not keep all of it, with a weight of one? Even then tanh shrinks it: after twenty words only 0.26 is left.'],
  ['fade', 'The signal fades backwards', 'old.grad', ATG, [move('grad', 1, 2, 6, true)],
    'Training works by sending a correction backwards, from the error to the words that caused it. In a recurrent network it passes through every step in between, multiplied each time. Here we measured it in a small untrained network, with the usual random start. Twenty words back, less than one millionth of the signal is left. This is the vanishing gradient.'],
  ['task', 'Can it learn to remember?', 'old.rnn', ATT, [move('task', 1, 1, 2), move('gapk', 1, 9, 5, true)],
    'So let us test it. A tiny model sees one of eight symbols, then a stretch of random noise, and at the end it must name the first symbol. Guessing gets one in eight. We train a new model for each length of noise, three times each, always with the same 2,000 training steps. All the results you will see were measured.'],
  ['rnnfail', 'The plain network fails at twenty', 'old.rnn', ATT, [move('chart', 1, 0.5, 1), move('rnnbar', 1, 2, 6, true)],
    'Here is the plain recurrent network. Each thin bar is one training run. With five symbols of noise it always learns the task. With ten, two runs learn it and one does not. With twenty, no run learns it, though one gets almost half right. With thirty and more, it is down at the level of guessing. The memory is there, but training cannot find how to use it.'],
  ['broke3', 'What broke: the plain memory', '', ATB, [move('broke', 3, 1.5, 1.2), move('mend', 3, 13.3, 1.2)],
    'The plain recurrent network broke because its memory is rewritten at every word. What was said long ago is squeezed thinner and thinner, and training cannot reach back to repair it. So the fix is to protect the memory: keep a second one that is not rewritten, and change it only on purpose.'],
  ['lstm', 'A memory with gates', 'old.lstm', ATL, [move('rail', 1, 1, 2), move('cell', 1, 4, 8, true)],
    'The answer of 1997 was the long short-term memory, or LSTM. It adds a second memory that runs straight along, like a conveyor belt. Nothing multiplies it by a weight matrix on the way. The network can only change it through gates: small learned valves, each between fully shut and fully open.'],
  ['gates', 'Forget, write, read', 'old.lstm', ATL, [move('cell', 0, 0, 0.1), move('gates', 3, 1, 12, true), move('cell', 1, 0.5, 14, true)],
    'There are three gates, usually called forget, input and output. The first decides how much of the old memory to keep. The second decides how much of the new word to write. The third decides how much of the memory to show to the rest of the network. The forget gate was added a few years after the original design, and it mattered a great deal.'],
  ['lstmhold', 'Same sentence, protected memory', 'old.lstm', ATH, [move('mem2', 7, 8, 12, true)],
    'Back to the same sentence, now with a protected memory. Think of the page again, but this time you may not rewrite it freely. For an ordinary word the network keeps 99 percent and writes only 2 percent. So 0.76 becomes 0.75, then 0.75, then 0.74. These ordinary words bring nothing new, so what gets written is zero. After the same six words it is still 0.72. I picked these gate values by hand. Below, in grey, is the plain memory.'],
  ['lstmnew', 'A word that should replace it', 'old.lstm', ATS, [move('swap', 1, 11, 1.5), move('swap', 2, 18, 1.5), move('swap', 3, 25, 1.5)],
    'Sometimes forgetting is right. Go back to just after robot, with 0.76 in memory. Suppose the next words are forget that, and the subject changes. Now the forget gate keeps only ten percent of the old memory, so 0.76 becomes 0.08. The write gate lets in ninety percent of the new content, which is minus 0.8, so minus 0.72. Add the two: the memory is now minus 0.64. The old topic is gone, on purpose.'],
  ['lstmread', 'Read only what is needed', 'old.lstm', ATS, [move('readg', 1, 4, 1.5)],
    'The third gate decides what to show. The memory is squashed by tanh, which gives minus 0.57, and the read gate lets ninety percent through: minus 0.51. That is the hidden state the rest of the network sees. The memory itself stays as it is, ready for the next word.'],
  ['lstmwho', 'Who sets the gates?', 'old.gate', ATS, [move('who', 1, 4, 2)],
    'Here I set them myself. In a real LSTM nobody does. Each gate is a tiny network of its own. It looks at the new word and the previous hidden state, and gives a number between zero and one. Its weights are learned with everything else. So the network learns for itself which words are worth keeping, and which should wipe the page.'],
  ['lstmgrad', 'More of the signal survives', 'old.grad', ATG, [move('gradl', 1, 2, 5, true)],
    'The same measurement as before, now with an LSTM in white. Twenty words back, almost one percent of the signal is left. That is small, but it is many thousands of times more than in the plain network. The straight conveyor belt gives the correction an easier road home.'],
  ['lstmbar', 'Further, but not far enough', 'old.lstm', ATT, [move('lstmbar', 1, 2, 6, true)],
    'And on our task the LSTM, in white, learns a gap of twenty in all three runs, where the plain network failed. But at thirty and fifty it fails too. These are tiny models, and larger ones trained longer do better. Still the pattern holds: gates stretch the memory, they do not make it unlimited.'],
  ['broke4', 'What broke: even the LSTM', '', ATB, [move('broke', 4, 1.5, 1.2), move('mend', 4, 15.0, 1.2)],
    'The LSTM remembers much longer, but not forever, and it still reads one word after another. In translation this hurt, because a whole sentence had to be remembered before a single word could be written. So the next fix is bold: do not try to remember everything. Keep it all, and look back at it.'],
  ['translate', 'Translating with two networks', 'old.seq', ATM, [move('enc', 1, 1, 5, true), move('one', 1, 7, 1.5), move('dec', 1, 10, 5, true)],
    'By 2014 LSTMs could translate. One network, the encoder, reads the French sentence word by word. Its final state is handed to a second network, the decoder, which writes the English sentence word by word. It was a breakthrough: the whole system learns from pairs of sentences.'],
  ['bottleneck', 'Everything through one vector', 'old.seq', ATM, [move('neck', 1, 2, 2)],
    'But look at the middle. The whole source sentence, long or short, has to pass through one vector of fixed size. Researchers saw that translation quality dropped as sentences got longer. Too much had to fit. The problem was no longer only training. It was the shape of the design.'],
  ['attend', 'Let the decoder look back', 'old.att', ATM, [move('neck', 0, 0, 0.8), move('att', 4, 2, 12, true)],
    'The fix, in 2014, was attention. Keep every state of the encoder, not only the last. When the decoder writes a word, it gives each source word a weight, and reads a weighted mix of their states. For "small" it looks mostly at "petit". The weights are learned. Long sentences stopped being such a problem.'],
  ['book', 'From memory, or with the book open', 'old.att', ATA, [move('states', 1, 2, 2)],
    'Imagine translating a page from memory: you read it once, close the book, and write. That is the single vector. Attention lets you keep the book open. Every source word keeps its own state. Here each state is just two numbers, chosen by hand: how much it is a thing, and how much it is about size.'],
  ['score', 'Ask, and compare', 'old.score', ATA, [move('asking', 1, 3, 1.5), move('scored', 4, 18, 8, true)],
    'The translator has written the, and now wants the next word. It makes a question: I want something about size. The network learns how to form that question; here I made up the numbers, 0.2 for thing and 2 for size. Each state is compared with the question: multiply the matching numbers and add them up. Le scores 0.22, petit 4.04, robot 1.00 and monte 1.78.'],
  ['weigh', 'Turn scores into shares', 'old.att', ATA, [move('weighed', 1, 4, 3)],
    'Softmax turns the four scores into shares that add up to 100 percent. Petit gets 85 percent, monte 9, robot 4 and le 2. This is the spotlight: most of it falls on one word, but not all of it. Nothing is chosen by a rule. The shares come straight from how well each state matches the question.'],
  ['mixed', 'Take a weighted mix', 'old.att', ATA, [move('mixedin', 1, 4, 3)],
    'Last, mix the states in those shares. The result is 0.33 for thing and 1.79 for size: mostly petit, with a little of the others. The translator reads this mix and writes small. For the next word it asks a new question, and the spotlight moves. Ask, compare, share, mix. Remember these four steps: the transformer is built from them.'],
  ['whychain', 'Then why keep the chain?', 'old.att', ATM, [move('nochain', 1, 6, 2)],
    'Now ask a bold question. If the decoder can look directly at any word, what is the chain for? Its job was to carry information forward, and attention does that in one jump. In 2017 a paper called Attention Is All You Need removed the recurrence entirely. That model is the transformer.'],
  ['sequential', 'One step after another', 'old.par', ATP, [move('seq', 8, 2, 12, true)],
    'Removing the chain also solves a second problem. A recurrent network must finish word one before it can start word two. A text of a thousand words means a thousand steps in a row. A graphics processor can do thousands of things at once, and here it mostly waits.'],
  ['parallel', 'All words at once', 'old.par', ATP, [move('all', 1, 4, 1.5)],
    'With attention alone, every word looks at every earlier word directly. None of them waits for another, so the whole layer is computed in one go. Training on huge amounts of text became practical, and that, more than anything, is why the models could grow so large.'],
  ['broke5', 'What broke: the chain', '', ATB, [move('broke', 5, 1.5, 1.2), move('mend', 5, 9.0, 1.2)],
    'Attention on top of an LSTM could look back, but the words were still processed one after another, in a chain. The last fix is to remove the chain and keep only the looking back. That is the transformer. Now let us check that it really solves the remembering problem.'],
  ['learnsall', 'And no gap is too far', 'old.att', ATT, [move('attbar', 1, 2, 6, true)],
    'Back to our task, with a single attention head, in green. It learns every gap, in every run, up to fifty. It does not have to carry the symbol through the noise. It goes back and reads it. For a gap of fifty that is one hop, not fifty.'],
  ['cost', 'What attention costs', 'old.pairs', ATP, [move('stairs', 1, 3, 3)],
    'It is not free. Every word is compared with itself and every earlier word, so for a thousand words there are about half a million pairs, and the work grows with the square of the length. And with no chain, the model does not know the word order unless we tell it. We will deal with both.'],
  ['recap', 'Why the transformer looks like this', 'old.ask', AT0, [move('guess', 0, 0, 0.5), move('guess', 1, 10, 2)],
    'So, the road here. Counting could not handle anything new. Windows had a fixed reach. Recurrent networks forgot, and had to work one step at a time, and gates only stretched that. Attention reads any word directly and runs in parallel. Next, we open the transformer, starting where text goes in: tokens. One note before we go on: that first transformer had two halves, and the model we open in this series, GPT-2, keeps only one. The last lecture shows both.'],
];

export const historyLesson: Lesson = {
  id: 'history',
  title: 'Before the transformer',
  summary: 'Counting, sliding windows, recurrent networks and LSTMs, what each could not do, and why attention replaced them.',
  channels: {
    names: 0, broke: 0, mend: 0, rule: 0, unit: 0, words1: 0, mem1: 0, grad1: 0, mem2: 0, swap: 0, readg: 0, who: 0, states: 0, asking: 0, scored: 0, weighed: 0, mixedin: 0, words: 0, like: 0, guess: 0, corpus: 0, gram: 0, explode: 0, field: 0, slide: 0, layers: 0, need: 0, read: 0, focus: 0, grad: 0, gradl: 0,
    task: 0, gapk: 0, chart: 0, rnnbar: 0, lstmbar: 0, attbar: 0, rail: 0, cell: 0, gates: 0, enc: 0, one: 0, dec: 0, neck: 0, att: 0, nochain: 0, seq: 0, all: 0, stairs: 0,
  },
  firstShot: AT0,
  steps: STEPS.map(([id, title, formula, shot, moves, notes], i) => step(i, id, title, formula, shot, moves, notes)),

  async create({ root, camera }) {
    const data = await loadData<HistoryData>('history');
    const hue = Object.fromEntries((['x', 'w', 'q', 's', 'z', 'p', 'bad', 'mute'] as const).map((h) => [h, new THREE.Color(theme[h])])) as Record<'x' | 'w' | 'q' | 's' | 'z' | 'p' | 'bad' | 'mute', THREE.Color>;
    const p = new THREE.Vector3(), a = new THREE.Vector3(), b = new THREE.Vector3(), c = new THREE.Color();
    const tag = (text: string, h: number, color: string = theme.ink) => new Tag(root, [{ text, color, weight: 500 }], h);
    const quiet = (text: string, h: number) => tag(text, h, theme.mute);
    const words = (n: number) => new Cells(root, n, { text: true, slot: 420 });
    const block = (cells: Cells, i: number, text: string, x: number, y: number, w: number, color: THREE.Color, on: number, dim = 0, dark = false) => {
      if (on < 0.002) { cells.hide(i); return; }
      cells.put(i, p.set(x, y, 0), IDENTITY, w * on, 1.25 * on, 0.5 * on, color, dim, 0.8);
      cells.label(i, text, p, IDENTITY, 0.27, smooth(on * 2 - 1), 3.1, dark);
    };

    // --- The question ----------------------------------------------------------------------------------------
    const sentence = words(WORDS.length + 1), guesses = GUESSES.map((g) => tag(g, 1, theme.z));
    // --- Counting --------------------------------------------------------------------------------------------
    const lines = CORPUS.map((l) => tag(l, 0.8)), green = tag(CORPUS[3], 0.95, theme.z);
    const contexts = [['the'], ['the', 'old'], ['the', 'blue']].map((ctx) => ({ ctx, next: following(ctx) }));
    const heads = contexts.map((k) => tag(`after “${k.ctx.join(' ')}”`, 0.95, theme.z));
    const nextNames = contexts.map((k) => k.next.map(([w]) => tag(w, 0.85)));
    const counts = new Cells(root, 4, { text: true, shadow: true }), nothing = tag('no counts: nothing to say', 0.95, theme.bad);
    const table = new Cells(root, 4, { shadow: true }), tableSizes = ['50 thousand', '2.5 billion', '127 trillion', '6 × 10¹⁸'].map((s) => tag(s, 0.85));
    const tableNames = ['1 word', '2 words', '3 words', '4 words'].map((s) => quiet(s, 0.75)), tableHead = tag('possible contexts (logarithmic)', 0.95);
    // --- Windows ---------------------------------------------------------------------------------------------
    const COLS = 11, DEPTH = 4, conv = new Cells(root, COLS * (DEPTH + 1), { plain: true }), wires = new Cells(root, COLS * DEPTH * 3, { plain: true });
    const reachName = new Tag(root, ' ', 1.05), needName = tag(`1,000 tokens apart: ${layersFor(1000)} layers`, 1.05);
    // --- Recurrent ---------------------------------------------------------------------------------------------
    const R = WORDS.length, inputs = words(R), cells = new Cells(root, R, { shape: barrel() }), links = new Cells(root, R * 2, { plain: true }), state = new Cells(root, 4, { plain: true });
    const stateName = tag('hidden state', 0.85), cellName = tag('one cell, used again', 0.85, theme.mute);
    // --- Gradient -------------------------------------------------------------------------------------------------
    const G = data.gradient.rnn.length, gradR = new Cells(root, G, { plain: true }), gradL = new Cells(root, G, { plain: true });
    const gradAxis = quiet('words back from the error', 0.8), gradTop = quiet('all of the signal', 0.7), gradLow = quiet('1 in 10 billion', 0.7);
    const backs = [0, 10, 20, G - 1].map((k) => ({ k, tag: quiet(`${k}`, 0.7) }));
    const gradNames = [tag('plain recurrent', 0.95, theme.mute), tag('LSTM', 0.95, theme.x)];
    const share = (v: number) => (v >= 0.01 ? `${fmt(v * 100, 0)}%` : v < 1e-6 ? `1 / ${Math.round(1 / v / 1e6)} million` : `1 / ${Math.round(1 / v).toLocaleString('en-US')}`);
    const at20 = [new Tag(root, `20 back: ${share(data.gradient.rnn[20])}`, 0.8), new Tag(root, `20 back: ${share(data.gradient.lstm[20])}`, 0.8)];
    // --- The recall task ---------------------------------------------------------------------------------------------
    const NOISE = 'kqzwvjxgkqzwvjxgkqzw', taskBlocks = words(14);
    const taskName = new Tag(root, ' ', 1), taskQ = tag('which symbol came first?', 0.95, theme.z);
    const MODELS = ['rnn', 'lstm', 'attention'] as const, bars = new Cells(root, data.gaps.length * 9, { plain: true }), chance = new Cells(root, 1, { plain: true });
    const gapNames = data.gaps.map((g) => quiet(`gap ${g}`, 0.75)), chanceName = quiet(`guessing: ${fmt(100 / data.keys, 1)}%`, 0.7), full = quiet('100%', 0.7);
    const modelNames = [tag('plain recurrent', 0.9, theme.mute), tag('LSTM', 0.9, theme.x), tag('one attention head', 0.9, theme.s)];
    // --- Gates -------------------------------------------------------------------------------------------------------
    const flows = new Cells(root, 2, { plain: true }), belt = new Cells(root, 3, { plain: true }), valves = new Cells(root, 3, { shape: valve() }), packet = new Cells(root, 1);
    const gateNames = ['forget gate', 'write gate', 'read gate'].map((s) => tag(s, 0.9)), memoryName = tag('cell memory', 0.95), wordName = quiet('new word', 0.85), outName = quiet('hidden state', 0.85);
    // --- Translation ----------------------------------------------------------------------------------------------------
    const src = words(4), tgt = words(4), enc = new Cells(root, 4, { shape: barrel() }), dec = new Cells(root, 4, { shape: barrel() });
    const mt = new Cells(root, 8, { plain: true }), neck = new Cells(root, 1), looks = new Cells(root, 16, { plain: true });
    const neckName = tag('one vector of fixed size', 0.9, theme.bad), mtNames = [quiet('encoder', 0.8), quiet('decoder', 0.8)];
    // --- All at once -------------------------------------------------------------------------------------------------------
    const P = 8, rowA = new Cells(root, P), rowB = new Cells(root, P), rowC = new Cells(root, P), chain = new Cells(root, P, { plain: true }), pairs = new Cells(root, (P * (P + 1)) / 2, { plain: true });
    const parNames = [tag('recurrent: one at a time', 0.95), tag('attention: all at once', 0.95, theme.s)], counter = new Tag(root, ' ', 1.2), once = new Tag(root, [{ text: '1 step', font: fonts.mono, color: theme.s }], 1.2);
    const stair = new Cells(root, 1, { shape: staircase(P) }), pairName = tag('1,000 words: about 500,000 pairs', 1);

    // --- What broke, and the fix -------------------------------------------------------------------------------
    const road = ROAD.map(([name, broke, fix]) => ({ name: tag(name, 0.95), broke: tag(broke || ' ', 0.85, theme.bad), fix: tag(fix || ' ', 0.85, theme.z) }));
    const roadHeads = [quiet('design', 0.75), quiet('what broke', 0.75), quiet('the fix', 0.75)];
    // --- A memory of one number --------------------------------------------------------------------------------
    const N1 = STORY.length, plain = recurrent(STORY.map((w) => w.x)), factor = carried(plain), kept = held(N1, plain[0]);
    const pageWords = words(N1), page = new Cells(root, N1, { text: true }), arrives = new Cells(root, N1, { text: true }), arrows = new Cells(root, N1 * 2, { plain: true });
    const unit = tag('with a weight of 1: the memory is 0.26 after 20 words', 0.95, theme.ink);
    const rule = tag('new memory  =  tanh( 0.6 × old  +  new word )', 1.05, theme.ink);
    const sum = new Tag(root, ' ', 1.05), far = tag('after 20 words: about 3 in 100,000', 0.95, theme.bad), shareName = quiet('how much of a change still arrives', 0.8);
    const holdWords = words(N1), holdCells = new Cells(root, N1, { text: true }), ghost = new Cells(root, N1, { text: true });
    const holdSum = new Tag(root, ' ', 1.05), holdName = tag('LSTM memory', 0.85, theme.x), ghostName = quiet('plain memory', 0.85);
    // --- One word through the gates -------------------------------------------------------------------------------
    const G0 = plain[0], CONTENT = -0.8, one = lstm(G0, CONTENT, NEWS);
    const nums = new Cells(root, 7, { text: true }), gatesAt = new Cells(root, 3, { shape: valve() }), pipes = new Cells(root, 7, { plain: true });
    const numNames = ['old memory', 'new content', 'kept', 'written', 'new memory', 'shown: hidden state'].map((t) => quiet(t, 0.8));
    const gateShares = [new Tag(root, `forget gate: keep ${two(NEWS.forget)}`, 0.8), new Tag(root, `write gate: ${two(NEWS.write)}`, 0.8), new Tag(root, `read gate: ${two(NEWS.read)}`, 0.8)];
    const squash = tag(`first tanh: ${two(Math.tanh(one.cell))}`, 0.8);
    const decides = tag('each gate reads the new word and the last hidden state', 0.95, theme.s);
    // --- Looking back --------------------------------------------------------------------------------------------------
    const look = lookBack(), bookWords = words(4), states = new Cells(root, 8, { text: true }), askCells = new Cells(root, 2, { text: true }), spot = new Cells(root, 4, { shape: barrel() });
    const shareBars = new Cells(root, 4, { text: true }), mixCells = new Cells(root, 2, { text: true }), rays = new Cells(root, 4, { plain: true });
    const features = [quiet(' ', 0.75)], askName = tag('the question', 0.85, theme.q), mixName = tag('the mix', 0.85, theme.z);
    const scoreTags = look.scores.map((v) => new Tag(root, [{ text: two(v), color: theme.s, font: fonts.mono }], 0.9)), scoreName = quiet('score', 0.75), weightName = quiet('share', 0.75);

    /** A numbered block: brighter means larger, and the number carries the sign. */
    const value = (cells: Cells, i: number, v: number, x: number, y: number, color: THREE.Color, on: number, w = 2.4, h = 1.7, size = 2.6) => {
      if (on < 0.002) { cells.hide(i); return; }
      cells.put(i, p.set(x, y, 0), IDENTITY, w * on, h * on, 0.9 * on, c.copy(color).multiplyScalar(0.3 + 0.7 * Math.min(1, Math.abs(v))), 0, 0.9);
      cells.label(i, two(v), p, IDENTITY, 0.47, smooth(on * 2 - 1), size, Math.abs(v) > 0.55);
    };
    const pipe = (cells: Cells, i: number, x0: number, y0: number, x1: number, y1: number, on: number) => {
      if (on < 0.002) cells.hide(i); else cells.line(i, a.set(x0, y0, -0.3).clone(), b.set(x1, y1, -0.3).clone(), 0.09, hue.mute, on, 0.2);
    };

    return (ch) => {
      const near = (x: number) => (Math.abs(ch['cam.x'] - x) < 60 ? 1 : 0);

      // --- What broke, and the fix -------------------------------------------------------------------
      const inRoad = near(ROAD_X);
      roadHeads.forEach((t, i) => t.place(p.set(ROAD_X + [-12, -2.6, 6][i], 4.6, 0), inRoad * smooth([ch.names, ch.broke, ch.mend][i]), camera, 'left'));
      road.forEach((row, i) => {
        const y = 3 - i * 1.85, on = inRoad * smooth(ch.names - i), told = inRoad * smooth(ch.broke - i);
        const past = smooth(ch.broke - i - 1); // earlier rows step back, the newest stays bright
        row.name.place(p.set(ROAD_X - 12, y, 0), on * (1 - 0.5 * past), camera, 'left');
        row.broke.place(p.set(ROAD_X - 2.6, y, 0), told * (1 - 0.55 * past), camera, 'left');
        row.fix.place(p.set(ROAD_X + 6, y, 0), inRoad * smooth(ch.mend - i) * (1 - 0.55 * past), camera, 'left');
      });

      // --- A memory of one number ----------------------------------------------------------------------
      const inCalc = near(CALC_X), mx = (i: number) => CALC_X + (i - (N1 - 1) / 2) * 3.7;
      const at1 = Math.min(N1, Math.max(0, Math.ceil(ch.mem1 - 0.001))), gradOn = smooth(ch.grad1);
      for (let i = 0; i < N1; i++) {
        const on = inCalc * smooth(ch.mem1 - i), w = inCalc * smooth(ch.words1 - i);
        block(pageWords, i, STORY[i].word, mx(i), -1.6, 3.1, hue.mute, w, i === at1 - 1 ? 0 : 0.45);
        value(page, i, plain[i], mx(i), 2, hue.x, on);
        pipe(arrows, i * 2, mx(i), -0.9, mx(i), 1.05, on);
        if (i) pipe(arrows, i * 2 + 1, mx(i - 1) + 1.25, 2, mx(i) - 1.25, 2, on); else arrows.hide(1);
        value(arrives, i, factor[i], mx(i), 4.6, hue.bad, inCalc * smooth(ch.grad1 - i), 2.4, 1.3);
      }
      pageWords.commit(); page.commit(); arrows.commit(); arrives.commit();
      if (inCalc && at1) sum.set([{ text: `tanh( ${two(0.6)} × ${two(at1 > 1 ? plain[at1 - 2] : 0)}  +  ${STORY[at1 - 1].x} )  =  ${two(plain[at1 - 1])}`, font: fonts.mono }]);
      sum.place(p.set(CALC_X, -4, 0), inCalc && at1 ? 1 - gradOn : 0, camera);
      far.place(p.set(CALC_X, -4, 0), inCalc * smooth(ch.grad1 - 6), camera);
      unit.place(p.set(CALC_X, -5.5, 0), inCalc * smooth(ch.unit) * gradOn, camera);
      rule.place(p.set(CALC_X, -4, 0), inCalc && !at1 ? smooth(ch.rule) : 0, camera);
      shareName.place(p.set(mx(0) - 1.2, 5.85, 0), inCalc * gradOn, camera, 'left');

      // --- The same sentence with a protected memory -------------------------------------------------------
      const inHold = near(HOLD_X), hx = (i: number) => HOLD_X + (i - (N1 - 1) / 2) * 3.7;
      const at2 = Math.min(N1, Math.max(0, Math.ceil(ch.mem2 - 0.001)));
      for (let i = 0; i < N1; i++) {
        const on = inHold * smooth(ch.mem2 - i), all = inHold * smooth(ch.mem2 * 3);
        block(holdWords, i, STORY[i].word, hx(i), -2.2, 3.1, hue.mute, all, i === at2 - 1 ? 0 : 0.45);
        value(holdCells, i, kept[i], hx(i), 3.2, hue.z, on);
        value(ghost, i, plain[i], hx(i), 0.2, hue.mute, on, 2.4, 1.3);
      }
      holdWords.commit(); holdCells.commit(); ghost.commit();
      if (inHold && at2 > 1) holdSum.set([{ text: `${two(QUIET.forget)} × ${two(kept[at2 - 2])}  +  ${two(QUIET.write)} × ${two(0)}  =  ${two(kept[at2 - 1])}`, font: fonts.mono }]);
      holdSum.place(p.set(HOLD_X, -4.3, 0), inHold && at2 > 1 ? 1 : 0, camera);
      holdName.place(p.set(hx(0) - 1.2, 4.8, 0), inHold * smooth(ch.mem2), camera, 'left');
      ghostName.place(p.set(hx(0) - 1.2, 1.55, 0), inHold * smooth(ch.mem2), camera, 'left');

      // --- One word through the gates --------------------------------------------------------------------------
      const inSwap = near(SWAP_X), x = (d: number) => SWAP_X + d, seen = inSwap, sw = ch.swap, rd = smooth(ch.readg);
      value(nums, 0, G0, x(-10), 3, hue.z, seen);
      value(nums, 1, CONTENT, x(-10), -2, hue.x, seen * smooth(sw * 2 - 0.5));
      value(nums, 2, one.kept, x(-1), 3, hue.z, seen * smooth(sw));
      value(nums, 3, one.written, x(-1), -2, hue.x, seen * smooth(sw - 1));
      value(nums, 4, one.cell, x(6), 0.6, hue.z, seen * smooth(sw - 2), 3, 2);
      value(nums, 5, one.out, x(12), -3, hue.x, seen * rd);
      nums.hide(6);
      nums.commit();
      [[-5.5, 3], [-5.5, -2], [9, -1.2]].forEach(([gx, gy], i) => {
        const on = seen * (i === 0 ? smooth(sw) : i === 1 ? smooth(sw - 1) : rd);
        if (on < 0.002) gatesAt.hide(i); else gatesAt.put(i, p.set(x(gx), gy, 0), IDENTITY, 1.5 * on, 1.8 * on, 1.5 * on, hue.w, 0, 1);
        gateShares[i].place(p.set(x(gx) - (i === 2 ? 2.6 : 0), gy + (i === 0 ? 2.2 : -1.9), 0.5), on, camera);
      });
      gatesAt.commit();
      pipe(pipes, 0, x(-8.7), 3, x(-2.3), 3, seen * smooth(sw)); pipe(pipes, 1, x(-8.7), -2, x(-2.3), -2, seen * smooth(sw - 1));
      pipe(pipes, 2, x(0.3), 3, x(4.4), 1.2, seen * smooth(sw - 2)); pipe(pipes, 3, x(0.3), -2, x(4.4), 0, seen * smooth(sw - 2));
      pipe(pipes, 4, x(7.6), 0.2, x(10.8), -2.4, seen * rd); pipes.hide(5); pipes.hide(6);
      pipes.commit();
      [[-10, 4.5], [-10, -3.5], [-1, 4.5], [-1, -3.5], [6, 2.4], [12, -4.6]].forEach(([nx, ny], i) => {
        const on = [seen, seen * smooth(sw * 2 - 0.5), seen * smooth(sw), seen * smooth(sw - 1), seen * smooth(sw - 2), seen * rd][i];
        numNames[i].place(p.set(x(nx), ny, 0), on, camera);
      });
      squash.place(p.set(x(12), -0.1, 0.5), seen * rd, camera);
      decides.place(p.set(x(5), 6.6, 0), seen * smooth(ch.who), camera);

      // --- Looking back ----------------------------------------------------------------------------------------------
      const inBook = near(BOOK_X), bx4 = (i: number) => BOOK_X - 9 + i * 4.6;
      for (let i = 0; i < 4; i++) {
        const on = inBook * smooth(ch.states * 4 - i);
        block(bookWords, i, SOURCE[i], bx4(i), -4.4, 3, hue.mute, on);
        for (let k = 0; k < 2; k++) value(states, i * 2 + k, SOURCE_STATES[i][k], bx4(i) + (k - 0.5) * 2.15, -2.4, hue.x, on, 2, 1.4, 2.2);
        const sc = inBook * smooth(ch.scored - i);
        scoreTags[i].place(p.set(bx4(i), -0.7, 0.5), sc, camera);
        const wt = inBook * smooth(ch.weighed), h = look.weights[i] * 4.4 * wt;
        if (wt < 0.002) shareBars.hide(i);
        else {
          shareBars.put(i, p.set(bx4(i), 0.3 + h / 2, 0), IDENTITY, 1.8, Math.max(0.08, h), 1.2, hue.s, 0, 0.9);
          shareBars.label(i, `${Math.round(look.weights[i] * 100)}%`, a.set(bx4(i), 0.3 + h + 0.55, 0.4), IDENTITY, 0, wt, 2.6);
        }
        const q = inBook * smooth(ch.asking);
        const ray = q * (1 - smooth((ch.scored - i) * 3));
        if (ray < 0.002) rays.hide(i); else rays.line(i, a.set(BOOK_X + 11, 3.6, -0.5).clone(), b.set(bx4(i), -1.6, -0.5).clone(), 0.04, hue.q, ray, 0.5);
      }
      spot.hide(0); spot.hide(1); spot.hide(2); spot.hide(3);
      for (let k = 0; k < 2; k++) {
        value(askCells, k, ASK[k], BOOK_X + 9.9 + k * 2.15, 4.4, hue.q, inBook * smooth(ch.asking), 2, 1.4, 2.2);
        value(mixCells, k, look.mix[k], BOOK_X + 9.9 + k * 2.15, 0.6, hue.z, inBook * smooth(ch.mixedin), 2, 1.4, 2.2);
      }
      bookWords.commit(); states.commit(); askCells.commit(); shareBars.commit(); mixCells.commit(); rays.commit(); spot.commit();
      askName.place(p.set(BOOK_X + 11, 6, 0), inBook * smooth(ch.asking), camera);
      mixName.place(p.set(BOOK_X + 11, 2.2, 0), inBook * smooth(ch.mixedin), camera);
      scoreName.place(p.set(bx4(0) - 2.4, -0.7, 0.5), inBook * smooth(ch.scored), camera, 'right');
      weightName.place(p.set(bx4(0) - 2.4, 1, 0.5), inBook * smooth(ch.weighed), camera, 'right');
      features[0].set([{ text: 'each state:  thing, size', color: theme.mute, weight: 500 }]);
      features[0].place(p.set(BOOK_X + 9.4, -2.4, 0.8), inBook * smooth(ch.states), camera, 'left');

      // --- The question ------------------------------------------------------------------------------
      const here = near(0);
      for (let i = 0; i <= R; i++) {
        const on = here * stagger(ch.words, i, R + 1), last = i === R;
        block(sentence, i, last ? '?' : WORDS[i], (i - R / 2) * 3.4, 0, 3.2, last ? hue.z : hue.mute, on, 0, last);
      }
      sentence.commit();
      guesses.forEach((t, i) => t.place(p.set(R / 2 * 3.4 - 0.2, 2 + i * 1.3, 0), here * stagger(ch.guess, i, guesses.length), camera));

      // --- Counting -----------------------------------------------------------------------------------
      const inCount = near(COUNT_X), ex = smooth(ch.explode), table0 = 1 - smooth(ex * 2);
      lines.forEach((t, i) => t.place(p.set(COUNT_X - 12.5, 3.6 - i * 1.3, 0), inCount * table0 * stagger(ch.corpus, i, lines.length) * (i === 3 ? 1 - ch.like : 1), camera, 'left'));
      green.place(p.set(COUNT_X - 12.5, 3.6 - 3 * 1.3, 0), inCount * table0 * ch.like, camera, 'left');
      const g = Math.min(2, Math.max(0, Math.round(ch.gram) - 1)), turn = ch.gram <= 1 ? 1 : Math.abs(Math.cos(Math.PI * clamp01(ch.gram - Math.floor(ch.gram))));
      const shown = inCount * table0 * smooth(ch.gram) * turn, total = contexts[g].next.reduce((s, [, n]) => s + n, 0);
      heads.forEach((t, i) => t.place(p.set(COUNT_X + 1.2, 5.2, 0), i === g ? shown : 0, camera, 'left'));
      for (let i = 0; i < 4; i++) {
        const found = contexts[g].next[i], x = COUNT_X + 2.5 + i * 2.8, h = found ? (found[1] / 4) * 6 * turn : 0;
        if (!found || shown < 0.002) counts.hide(i);
        else {
          counts.put(i, p.set(x, -3 + h / 2, 0), IDENTITY, 1.7, Math.max(0.05, h), 1.4, hue.z);
          counts.label(i, `${found[1]} of ${total}`, a.set(x, -3 + h + valueLift(camera, 1.4), 0), camera.quaternion, 0, shown, 2.4);
        }
        nextNames.forEach((set, k) => set[i]?.place(p.set(x, -4, 0.7), k === g ? shown : 0, camera));
      }
      counts.commit();
      nothing.place(p.set(COUNT_X + 6, 0, 0), g === 2 ? shown : 0, camera);
      for (let i = 0; i < 4; i++) {
        const on = inCount * stagger(clamp01(ex * 2 - 1), i, 4), x = COUNT_X - 6 + i * 4.6, h = Math.log10(VOCAB ** (i + 1)) * 0.46 * on;
        if (on < 0.002) table.hide(i);
        else {
          table.put(i, p.set(x, -4 + h / 2, 0), IDENTITY, 2.4, Math.max(0.05, h), 2, i ? hue.bad : hue.z);
        }
        tableSizes[i].place(p.set(x, -4 + h + 0.7, 0), on, camera);
        tableNames[i].place(p.set(x, -5, 1), on, camera);
      }
      table.commit();
      tableHead.place(p.set(COUNT_X - 8, 5.8, 0), inCount * smooth(ex * 2 - 1), camera, 'left');

      // --- Windows ---------------------------------------------------------------------------------------
      const inCnn = near(CNN_X), depth = ch.layers, field = smooth(ch.field), seeing = Math.max(1, Math.ceil(depth - 0.001));
      const at = ch.slide > 0.001 ? 2 + Math.round(ch.slide * (COLS - 3)) : COLS - 1, cx = (i: number) => CNN_X + (i - (COLS - 1) / 2) * 2.2, cy = (l: number) => -4 + l * 2.3;
      for (let l = 0; l <= DEPTH; l++) for (let i = 0; i < COLS; i++) {
        const n = l * COLS + i, on = inCnn * field * (l === 0 ? 1 : l === 1 ? 1 : smooth(depth - (l - 1)));
        // What the chosen top block depends on: at layer l, the positions within two per layer below it.
        const top = seeing, inside = l <= top && i <= at && i >= at - 2 * (top - l);
        if (on < 0.002) { conv.hide(n); continue; }
        conv.put(n, p.set(cx(i), cy(l), 0), IDENTITY, 1.5 * on, 0.9 * on, 0.9 * on, inside ? hue.z : l ? hue.x : hue.mute, inside ? 0 : 0.6, 0.85);
      }
      for (let l = 1; l <= DEPTH; l++) for (let i = 0; i < COLS; i++) for (let k = 0; k < 3; k++) {
        const n = ((l - 1) * COLS + i) * 3 + k, on = inCnn * field * (l <= seeing ? (l === 1 ? 1 : smooth(depth - (l - 1))) : 0);
        const lit = i <= at && i >= at - 2 * (seeing - l);
        if (on < 0.002 || !lit || i - k < 0) { wires.hide(n); continue; }
        wires.line(n, a.set(cx(i - k), cy(l - 1) + 0.45, 0).clone(), b.set(cx(i), cy(l) - 0.45, 0).clone(), 0.08, hue.z, on, 0.2);
      }
      conv.commit(); wires.commit();
      reachName.set([{ text: `${reach(seeing)} words in view`, color: theme.z }]);
      reachName.place(p.set(CNN_X + 11.5, 6.9, 0), inCnn * smooth(ch.field * 2 - 1) * (1 - smooth(ch.need)), camera, 'right');
      needName.place(p.set(CNN_X + 11.5, 6.9, 0), inCnn * smooth(ch.need), camera, 'right');

      // --- Recurrent ------------------------------------------------------------------------------------------
      const inRnn = near(RNN_X), rx = (i: number) => RNN_X + (i - (R - 1) / 2) * 3.9, focus = smooth(ch.focus);
      const now = Math.min(R - 1, Math.max(0, Math.floor(ch.read - 0.6)));
      for (let i = 0; i < R; i++) {
        const on = inRnn * smooth(ch.read - i), seen = inRnn * smooth(ch.read * 2 - i);
        block(inputs, i, WORDS[i], rx(i), -3.8, 3.1, hue.mute, seen, i === now ? 0 : 0.45);
        if (on < 0.002) { cells.hide(i); links.hide(i * 2); links.hide(i * 2 + 1); continue; }
        cells.put(i, p.set(rx(i), 0, 0), IDENTITY, 1.9 * on, 2.2 * on, 1.9 * on, hue.x, i === now ? 0 : 0.5, i === now ? 1.1 : 0.8);
        links.line(i * 2, a.set(rx(i), -3.1, 0).clone(), b.set(rx(i), -1.2, 0).clone(), 0.12, hue.mute, on);
        if (i) links.line(i * 2 + 1, a.set(rx(i - 1) + 1, 0, 0).clone(), b.set(rx(i) - 1, 0, 0).clone(), 0.16, hue.z, on, 0.1);
        else links.hide(1);
      }
      inputs.commit(); cells.commit(); links.commit();
      const sx = rx(now);
      for (let k = 0; k < 4; k++) {
        const on = inRnn * smooth(ch.read * 3), v = 0.5 + 0.5 * Math.sin((now + 1) * 1.7 + k * 2.3); // brightness only: it changes with every word
        if (on < 0.002) state.hide(k);
        else state.put(k, p.set(sx, 2.1 + k * 0.85, 0), IDENTITY, (0.75 + 0.25 * focus) * on, 0.75 * on, 0.75 * on, c.copy(hue.x).multiplyScalar(0.3 + 0.7 * v));
      }
      state.commit();
      stateName.place(p.set(sx + 0.9, 3.4, 0), inRnn * smooth(ch.read), camera, 'left');
      cellName.place(p.set(rx(0) - 0.8, 2.2, 0), inRnn * smooth((ch.read - 2.6) * 2) * (1 - smooth((ch.read - 3.5) / 2)), camera, 'left');

      // --- Gradient ------------------------------------------------------------------------------------------------
      const inGrad = near(GRAD_X), gx = (k: number) => GRAD_X + 11 - k * 0.76, gh = (v: number) => Math.max(0.05, (Math.log10(Math.max(v, 1e-10)) + 10) * 0.7);
      const lstm = smooth(ch.gradl);
      for (let k = 0; k < G; k++) for (const [set, values, on0, col, dz] of [[gradR, data.gradient.rnn, ch.grad, hue.mute, 0.45], [gradL, data.gradient.lstm, ch.gradl, hue.x, -0.45]] as const) {
        const on = inGrad * stagger(on0, k, G, 0.8), h = gh(values[k]) * on;
        if (on < 0.002) set.hide(k); else set.put(k, p.set(gx(k), -2.6 + h / 2, dz), IDENTITY, 0.52, h, 0.6, col, 0, 0.9);
      }
      gradR.commit(); gradL.commit();
      const told = inGrad * smooth(ch.grad * 4);
      backs.forEach(({ k, tag: t }) => t.place(p.set(gx(k), -3.3, 0.8), told, camera));
      gradAxis.place(p.set(GRAD_X, -4.3, 0.8), told, camera);
      gradTop.place(p.set(gx(0) + 1.3, 4.4, 0), told, camera, 'left');
      gradLow.place(p.set(gx(0) + 1.3, -2.4, 0), told, camera, 'left');
      gradNames[0].place(p.set(GRAD_X - 11, 6, 0), told, camera, 'left');
      gradNames[1].place(p.set(GRAD_X - 11, 4.8, 0), inGrad * lstm, camera, 'left');
      at20[0].place(p.set(gx(20), 2.6, 1), told * smooth(ch.grad * 3 - 2) * (1 - lstm), camera);
      at20[1].place(p.set(gx(20), 4.6, 1), inGrad * smooth(ch.gradl * 3 - 2), camera);

      // --- The recall task --------------------------------------------------------------------------------------------
      const inTask = near(TASK_X), chart = smooth(ch.chart), gap = ch.gapk > 0.5 ? 10 : 5;
      for (let i = 0; i < 14; i++) {
        const used = i < gap + 2, on = used ? inTask * (1 - chart) * stagger(ch.task, i, gap + 2) : 0, key = i === 0, ask = i === gap + 1;
        const x = TASK_X + (i - (gap + 1) / 2) * 1.8;
        block(taskBlocks, i, key ? 'C' : ask ? '?' : NOISE[i], x, 0, 1.65, key ? hue.x : ask ? hue.z : hue.mute, on, 0, key || ask);
      }
      taskBlocks.commit();
      taskName.set([{ text: `one symbol of ${data.keys}, then ${gap} of noise`, color: theme.ink }]);
      taskName.place(p.set(TASK_X, 2.6, 0), inTask * (1 - chart) * smooth(ch.task * 2 - 1), camera);
      taskQ.place(p.set(TASK_X, -2.6, 0), inTask * (1 - chart) * smooth(ch.task * 2 - 1), camera);
      const bx = (n: number) => TASK_X - 8.8 + n * 5, H = 8;
      let at3 = 0;
      MODELS.forEach((m, k) => {
        const amount = [ch.rnnbar, ch.lstmbar, ch.attbar][k];
        data.gaps.forEach((_, n) => data.accuracy[m][n].forEach((v, seed) => {
          const i = at3++, on = inTask * chart * stagger(amount, n, data.gaps.length, 0.6), h = Math.max(0.05, v * H) * on;
          if (on < 0.002) bars.hide(i);
          else bars.put(i, p.set(bx(n) + (k - 1) * 1.35 + (seed - 1) * 0.4, -3.4 + h / 2, 0), IDENTITY, 0.34, h, 0.8, k === 0 ? hue.mute : k === 1 ? hue.x : hue.s, 0, 0.9);
        }));
        modelNames[k].place(p.set(TASK_X - 11 + [0, 7.4, 11.8][k], 6.2, 0), inTask * chart * smooth(amount * 3), camera, 'left');
      });
      bars.commit();
      const line = inTask * chart;
      if (line < 0.002) chance.hide(0); else chance.line(0, a.set(bx(0) - 2.4, -3.4 + H / data.keys, 0.6).clone(), b.set(bx(4) + 2.4, -3.4 + H / data.keys, 0.6).clone(), 0.05, hue.bad, line);
      chance.commit();
      data.gaps.forEach((_, n) => gapNames[n].place(p.set(bx(n), -4.3, 0.7), line, camera));
      chanceName.place(p.set(bx(4) + 2.4, -3.4 + H / data.keys + 0.7, 0.6), line * (1 - smooth(ch.attbar * 3)), camera, 'right');
      full.place(p.set(bx(0) - 2.6, 4.6, 0), line, camera, 'right');

      // --- Gates -----------------------------------------------------------------------------------------------------------
      const inGate = near(GATE_X), rail = smooth(ch.rail), gx0 = [GATE_X - 6.5, GATE_X, GATE_X + 6.5];
      for (let i = 0; i < 3; i++) {
        const on = inGate * (i === 0 ? rail : 0);
        if (i === 0) { if (on < 0.002) belt.hide(0); else belt.line(0, a.set(GATE_X - 11.5, 2.4, 0).clone(), b.set(GATE_X + 11.5, 2.4, 0).clone(), 0.34, hue.z, rail, 0.25); }
        else belt.hide(i);
      }
      belt.commit();
      gx0.forEach((x, i) => {
        const on = inGate * rail, lit = smooth(ch.gates - i) * (1 - smooth(ch.gates - i - 1) * (ch.gates < 2.99 ? 1 : 0));
        if (on < 0.002) valves.hide(i); else valves.put(i, p.set(x, 0.6, 0), IDENTITY, 1.7 * on, 2 * on, 1.7 * on, hue.w, 0.35 * (1 - lit), 0.85 + 0.4 * lit);
        gateNames[i].place(p.set(x + 2.5, 0.5, 1), inGate * smooth(ch.gates - i), camera);
      });
      valves.commit();
      for (const [n, from, to, amount] of [[0, [gx0[1], -3.1], [gx0[1], -0.6], smooth(ch.gates)], [1, [gx0[2], -0.6], [gx0[2], -3.1], smooth(ch.gates - 2)]] as const) {
        if (inGate * amount < 0.002) flows.hide(n); else flows.line(n, a.set(from[0], from[1], 0).clone(), b.set(to[0], to[1], 0).clone(), 0.08, hue.mute, amount, 0.2);
      }
      flows.commit();
      const run = ch.cell, px = GATE_X - 11 + run * 22, size = 1.3 - 0.45 * smooth((px - gx0[0]) * 2) + 0.55 * smooth((px - gx0[1]) * 2);
      if (inGate * rail < 0.002 || run < 0.001) packet.hide(0); else packet.put(0, p.set(px, 2.4, 0), IDENTITY, size, size, size, hue.z, 0, 1.1);
      packet.commit();
      memoryName.place(p.set(GATE_X - 11.5, 4, 0), inGate * rail, camera, 'left');
      wordName.place(p.set(gx0[1], -3.9, 0), inGate * smooth(ch.gates), camera);
      outName.place(p.set(gx0[2], -3.9, 0), inGate * smooth(ch.gates - 2), camera);

      // --- Translation ---------------------------------------------------------------------------------------------------------
      const inMt = near(MT_X), sx4 = (i: number) => MT_X - 11 + i * 3.4, tx4 = (i: number) => MT_X + 0.8 + i * 3.4;
      const direct = smooth(ch.att), gone = smooth(ch.nochain), neckOn = inMt * smooth(ch.one) * (1 - smooth(ch.att * 2));
      for (let i = 0; i < 4; i++) {
        const e = inMt * smooth(ch.enc * 5 - i), d = inMt * smooth(ch.dec * 5 - i);
        block(src, i, SOURCE[i], sx4(i), -4, 2.9, hue.mute, e);
        block(tgt, i, TARGET[i], tx4(i), 4, 2.9, hue.z, d, 0, true);
        if (e < 0.002) enc.hide(i); else enc.put(i, p.set(sx4(i), -1.6, 0), IDENTITY, 1.3 * e, 1.5 * e, 1.3 * e, hue.x, 0, 0.8);
        if (d < 0.002) dec.hide(i); else dec.put(i, p.set(tx4(i), 1.4, 0), IDENTITY, 1.3 * d, 1.5 * d, 1.3 * d, hue.x, 0, 0.8);
        if (i < 3) {
          mt.line(i, a.set(sx4(i) + 0.7, -1.6, 0).clone(), b.set(sx4(i + 1) - 0.7, -1.6, 0).clone(), 0.12, hue.mute, smooth(ch.enc * 5 - i - 1) * inMt * (1 - gone));
          mt.line(3 + i, a.set(tx4(i) + 0.7, 1.4, 0).clone(), b.set(tx4(i + 1) - 0.7, 1.4, 0).clone(), 0.12, hue.mute, smooth(ch.dec * 5 - i - 1) * inMt * (1 - gone));
        }
      }
      const through = inMt * (1 - smooth(ch.att * 2));
      mt.line(6, a.set(sx4(3), -1, 0).clone(), b.set(MT_X - 0.4, 0, 0).clone(), 0.14, hue.bad, smooth(ch.one) * through);
      mt.line(7, a.set(MT_X + 0.4, 0, 0).clone(), b.set(tx4(0), 0.8, 0).clone(), 0.14, hue.bad, smooth(ch.one * 2 - 1) * through);
      mt.commit(); src.commit(); tgt.commit(); enc.commit(); dec.commit();
      const squeeze = smooth(ch.neck);
      if (neckOn < 0.002) neck.hide(0); else neck.put(0, p.set(MT_X, 0, 0), IDENTITY, (0.9 + 0.4 * squeeze) * neckOn, (0.9 + 0.4 * squeeze) * neckOn, neckOn, hue.bad, 0, 0.9 + 0.4 * squeeze);
      neck.commit();
      neckName.place(p.set(MT_X + 1.4, -0.7, 1), neckOn * squeeze, camera, 'left');
      const writing = Math.min(3, Math.floor(Math.max(0, ch.att - 0.001)));
      for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) {
        // One learned pattern, drawn and not measured: each target word mostly reads its own source word.
        const weight = i === j ? 1 : Math.abs(i - j) === 1 ? 0.25 : 0.08, on = inMt * smooth(ch.att - i);
        if (on < 0.002) looks.hide(i * 4 + j);
        else looks.line(i * 4 + j, a.set(sx4(j), -0.8, 0).clone(), b.set(tx4(i), 0.6, 0).clone(), 0.02 + 0.26 * weight, hue.s, on, i === writing || ch.att > 3.99 ? 0.1 + (1 - weight) * 0.3 : 0.75);
      }
      looks.commit();
      mtNames[0].place(p.set(sx4(0) - 1.6, -1.6, 0), inMt * smooth(ch.enc * 3) * (1 - direct * 0), camera, 'right');
      mtNames[1].place(p.set(tx4(3) + 1.2, 1.4, 0), inMt * smooth(ch.dec * 3), camera, 'left');

      // --- All at once --------------------------------------------------------------------------------------------------------------
      const inPar = near(PAR_X), qx = (i: number) => PAR_X + (i - (P - 1) / 2) * 2.7, stairs = smooth(ch.stairs);
      for (let i = 0; i < P; i++) {
        const base = inPar * smooth(ch.seq * 4) * (1 - stairs), done = smooth(ch.seq - i);
        if (base < 0.002) { rowA.hide(i); chain.hide(i); } else {
          rowA.put(i, p.set(qx(i), 3, 0), IDENTITY, 1.7 * base, 1.2 * base, 0.8, done > 0.5 ? hue.z : hue.mute, 0, 0.85);
          if (i) chain.line(i, a.set(qx(i - 1) + 0.9, 3, 0).clone(), b.set(qx(i) - 0.9, 3, 0).clone(), 0.12, hue.mute, base); else chain.hide(0);
        }
        const b2 = inPar * Math.max(smooth(ch.all * 3), stairs);
        if (b2 < 0.002) rowB.hide(i); else rowB.put(i, p.set(qx(i), -3.8, 0), IDENTITY, 1.7 * b2, 1.2 * b2, 0.8, hue.z, 0, 0.85);
        if (b2 < 0.002) rowC.hide(i); else rowC.put(i, p.set(qx(i), -0.2, 0), IDENTITY, 1.7 * b2, 1.2 * b2, 0.8, hue.mute, 0, 0.85);
      }
      rowA.commit(); rowB.commit(); rowC.commit(); chain.commit();
      let n2 = 0;
      for (let i = 0; i < P; i++) for (let j = 0; j <= i; j++, n2++) {
        const on = inPar * smooth(ch.all);
        // From each word to itself and every earlier one, all drawn at the same moment.
        if (on < 0.002) pairs.hide(n2);
        else pairs.line(n2, a.set(qx(i), -3.15, 0).clone(), b.set(qx(j), -0.85, 0).clone(), 0.045, hue.s, on, 0.25);
      }
      pairs.commit();
      parNames[0].place(p.set(qx(0) - 1, 4.6, 0), inPar * smooth(ch.seq * 4) * (1 - stairs), camera, 'left');
      parNames[1].place(p.set(qx(0) - 1, 1.2, 0), inPar * smooth(ch.all) * (1 - stairs), camera, 'left');
      counter.set([{ text: ch.seq >= P - 0.01 ? `${P} steps` : `step ${Math.min(P, Math.ceil(ch.seq))} of ${P}`, font: fonts.mono }]);
      once.place(p.set(qx(P - 1) + 1, 1.2, 0), inPar * smooth(ch.all) * (1 - stairs), camera, 'right');
      counter.place(p.set(qx(P - 1) + 1, 5.8, 0), inPar * smooth(ch.seq * 4) * (1 - stairs), camera, 'right');
      if (inPar * stairs < 0.002) stair.hide(0); else stair.put(0, p.set(PAR_X, 3.4, 0), IDENTITY, 4.6 * stairs, 4.6 * stairs, 1, hue.s, 0, 0.85);
      stair.commit();
      pairName.place(p.set(PAR_X + 8, 3.4, 0), inPar * stairs, camera);
    };
  },
};
