import * as THREE from 'three';
import type { Lesson } from '../engine/lesson.ts';
import { Tag } from '../engine/text.ts';
import { stagger } from '../engine/timeline.ts';
import { Icons, type IconKind } from './Icons.ts';

const KINDS: Array<[IconKind, string]> = [['norm', 'norm'], ['qkv', 'Q, K, V'], ['softmax', 'softmax'], ['attention', 'attention'], ['add', 'add'], ['mlp', 'MLP'], ['cache', 'KV cache'], ['latent', 'latent'], ['indexer', 'indexer'], ['full', 'no mask'], ['cross', 'cross'], ['router', 'router']];

/** Not a lecture: the parts side by side, for whoever builds the next one. Open it with ?lesson=parts. */
export const sheet: Lesson = {
  id: 'parts', title: 'The parts', summary: 'Every part of the model and its shape.',
  channels: { colour: 0, grey: 0 },
  firstShot: { x: 0, y: -0.3, z: 0, r: 74, az: -16, el: 9 },
  steps: [{
    id: 'shapes', title: 'One shape for each part',
    notes: 'Above in their own colours, below without colour. If two shapes look alike in the lower row, one of them has to change.',
    moves: [{ ch: 'colour', to: 1, at: 0.2, dur: 1.4, ease: 'linear' }, { ch: 'grey', to: 1, at: 1.4, dur: 1.4, ease: 'linear' }],
  }],
  create({ root, camera }) {
    const n = KINDS.length, icons = new Icons(root, [...KINDS, ...KINDS].map(([k]) => k)), names = KINDS.map(([, t]) => new Tag(root, t, 0.8));
    const grey = new THREE.Color('#aab2c0'), p = new THREE.Vector3(), x = (i: number) => (i - (n - 1) / 2) * 4.3;
    return (ch) => {
      KINDS.forEach((_, i) => {
        const a = stagger(ch.colour, i, n), b = stagger(ch.grey, i, n);
        icons.put(i, { x: x(i), y: 3, size: 3 * a }); icons.put(n + i, { x: x(i), y: -3.4, size: 3 * b, color: grey });
        names[i].place(p.set(x(i), 0.2, 0), a, camera);
      });
      icons.commit();
    };
  },
};
