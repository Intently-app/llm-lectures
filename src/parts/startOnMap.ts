import * as THREE from 'three';
import type { Lesson } from '../engine/lesson.ts';
import { easings, lerp, smooth } from '../engine/timeline.ts';
import { loadData } from '../lessons/data.ts';
import { AT, COMPLETE, Machine, WHOLE, type MachineData, type PartId } from './Machine.ts';

/** The spot inside the model that a lecture opens from. */
const SPOT: Record<PartId, { x: number; y: number }> = {
  tokens: { x: AT.words, y: 0 }, embeddings: { x: -34, y: 0 }, attention: { x: AT.attention, y: 0 }, softmax: { x: AT.softmax, y: 0 },
  heads: { x: AT.attention + 1, y: 0 }, mlp: { x: AT.mlp, y: 0 }, next: { x: 41, y: 0 }, cache: { x: AT.attention, y: -7.3 },
};
/** Seconds the model needs to fold into the lecture's part, and when the lecture's own first moves begin. */
const LEAVE = 1.8, BEGIN = 1.1;
/** How far `leave` has come by then. Until that moment the lecture's own objects stay hidden, whatever they draw at rest. */
const BEGUN = easings.inOut(BEGIN / LEAVE);

/**
 * Puts a "you are here" step in front of a lecture: the whole model, with this lecture's part lit and named. On the
 * next step the model folds into that part, exactly where the lecture's first scene stands.
 */
export function startOnMap(lesson: Lesson, part: PartId, notes: string): Lesson {
  const [first, ...rest] = lesson.steps, to = first.shot ?? lesson.firstShot, spot = SPOT[part];
  const shift = { x: lesson.firstShot.x - spot.x, y: lesson.firstShot.y - spot.y, z: lesson.firstShot.z };
  const later = <T extends { at?: number }>(m: T): T => ({ ...m, at: (m.at ?? 0) + BEGIN });
  return {
    ...lesson,
    channels: { ...lesson.channels, here: 0, leave: 0 },
    firstShot: { ...WHOLE, x: WHOLE.x + shift.x, y: WHOLE.y + shift.y, z: WHOLE.z + shift.z },
    steps: [
      { id: 'here', title: 'You are here', notes, moves: [{ ch: 'here', to: 1, at: 0.6, dur: 2 }], hold: 2.5 },
      { ...first, shot: to, shotDur: 2.6, detail: first.detail && later(first.detail), moves: [{ ch: 'leave', to: 1, dur: LEAVE }, ...(first.moves ?? []).map(later)] },
      ...rest,
    ],
    async create(ctx) {
      const scene = new THREE.Group();
      ctx.root.add(scene);
      const [update, data] = await Promise.all([lesson.create({ ...ctx, root: scene }), loadData<MachineData>('overview')]);
      const machine = new Machine(ctx.root, data), pivot = new THREE.Vector3(spot.x, spot.y, 0), corner = new THREE.Vector3(shift.x, shift.y, shift.z);
      return (ch) => {
        update(ch);
        scene.visible = ch.leave >= BEGUN - 1e-6;
        const size = 1 - smooth(ch.leave), g = machine.group;
        g.visible = size > 0.004;
        if (!g.visible) return;
        g.scale.setScalar(size);
        g.position.copy(corner).addScaledVector(pivot, 1 - size); // the pivot stays where it is
        const lit = smooth(ch.here * 2);
        machine.update({ ...COMPLETE, rest: lerp(1, 0, lit), lit: { [part]: 1 }, map: smooth(ch.here * 2 - 1) * (1 - smooth(ch.leave * 4)), only: part }, ctx.camera);
      };
    },
  };
}
