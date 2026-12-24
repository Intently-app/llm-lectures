/**
 * A lesson's animation is a set of named number channels. Steps move channels; `at(t)` returns every
 * channel's value at time t without any memory of earlier frames. That is what makes live playback,
 * scrubbing backwards and video export show exactly the same picture.
 */
import type { TextRun } from './text.ts';

export type Ease = 'inOut' | 'out' | 'in' | 'linear';
export type Channels = Record<string, number>;

export interface Move {
  ch: string;
  to: number;
  /** Seconds after the step starts. Default 0. */
  at?: number;
  /** Seconds. Default 1.2. 0 jumps. */
  dur?: number;
  ease?: Ease;
}
/** Where the camera looks (x, y, z), how far away it is (r), and from where (degrees). */
export interface Shot { x: number; y: number; z: number; r: number; az: number; el: number }

export interface Step {
  id: string;
  /** A few words on screen. The narration carries the explanation. */
  title: string;
  /** Key in src/lessons/formulas.ts. */
  formula?: string;
  /** A line at the bottom, from `at` seconds into the step: worked numbers (right) or a sentence (left). */
  detail?: { runs: TextRun[]; at: number; side?: 'left' | 'right' };
  /** Speaker notes: only in the presenter panel, never in the video. */
  notes: string;
  shot?: Shot;
  /** Seconds the camera takes. Default 1.8. */
  shotDur?: number;
  moves?: Move[];
  /** Degrees the camera slowly turns once its shot has arrived, until the step ends: a long explanation is not a still picture. */
  drift?: number;
  /** Seconds the finished picture stays, in exports and autoplay. Default 1.5. */
  hold?: number;
}

/** How fast the script is read. A step lasts at least as long as its notes take to say, so an export only needs the voice. */
export const WORDS_PER_MINUTE = 140;
export const spoken = (notes: string) => (notes.split(/\s+/).filter(Boolean).length * 60) / WORDS_PER_MINUTE;

export const easings: Record<Ease, (p: number) => number> = {
  linear: (p) => p,
  in: (p) => p * p * p,
  out: (p) => 1 - (1 - p) ** 3,
  inOut: (p) => (p < 0.5 ? 4 * p * p * p : 1 - (-2 * p + 2) ** 3 / 2),
};

interface Segment { start: number; end: number; from: number; to: number; ease: Ease }

export interface StepSpan { start: number; /** animation finished */ settled: number; /** hold finished */ end: number }

const SHOT_KEYS = ['x', 'y', 'z', 'r', 'az', 'el'] as const;

export class Timeline {
  readonly spans: StepSpan[] = [];
  readonly duration: number;
  private readonly segments = new Map<string, Segment[]>();
  private readonly initial: Channels;

  constructor(steps: Step[], initial: Channels, firstShot: Shot) {
    this.initial = { ...initial };
    for (const k of SHOT_KEYS) this.initial[`cam.${k}`] = firstShot[k];

    const all: Array<{ ch: string; start: number; end: number; to: number; ease: Ease }> = [];
    let t = 0, az = firstShot.az;
    for (const step of steps) {
      let settled = 0.6; // long enough for the title to fade in
      const add = (ch: string, to: number, at: number, dur: number, ease: Ease) => {
        if (!(ch in this.initial)) throw new Error(`Step "${step.id}" moves unknown channel "${ch}"`);
        all.push({ ch, start: t + at, end: t + at + dur, to, ease });
        settled = Math.max(settled, at + dur);
      };
      if (step.shot) for (const k of SHOT_KEYS) add(`cam.${k}`, step.shot[k], 0, step.shotDur ?? 1.8, 'inOut');
      for (const m of step.moves ?? []) add(m.ch, m.to, m.at ?? 0, m.dur ?? 1.2, m.ease ?? 'inOut');
      const end = t + Math.max(settled + (step.hold ?? 1.5), spoken(step.notes));
      this.spans.push({ start: t, settled: t + settled, end });
      if (step.shot) az = step.shot.az;
      if (step.drift) {
        const from = step.shot ? step.shotDur ?? 1.8 : 0;
        az += step.drift;
        all.push({ ch: 'cam.az', start: t + from, end, to: az, ease: 'linear' });
      }
      t = end;
    }
    this.duration = t;

    all.sort((a, b) => a.start - b.start);
    for (const m of all) {
      const list = this.segments.get(m.ch) ?? [];
      // Start from wherever the channel is, so overlapping moves never jump.
      const from = this.value(m.ch, m.start, list);
      list.push({ start: m.start, end: m.end, from, to: m.to, ease: m.ease });
      this.segments.set(m.ch, list);
    }
  }

  private value(ch: string, t: number, list: Segment[]): number {
    for (let i = list.length - 1; i >= 0; i--) {
      const s = list[i];
      if (t < s.start) continue;
      if (t >= s.end - 1e-9) return s.to; // start + duration can miss the step's end by one bit
      return s.from + (s.to - s.from) * easings[s.ease]((t - s.start) / (s.end - s.start));
    }
    return this.initial[ch];
  }

  at(t: number): Channels {
    const out: Channels = {};
    for (const ch in this.initial) out[ch] = this.value(ch, t, this.segments.get(ch) ?? []);
    return out;
  }

  stepAt(t: number): number {
    for (let i = this.spans.length - 1; i > 0; i--) if (t >= this.spans[i].start) return i;
    return 0;
  }
}

export const clamp01 = (v: number) => Math.min(1, Math.max(0, v));
export const lerp = (a: number, b: number, p: number) => a + (b - a) * p;
export const smooth = (p: number) => { const c = clamp01(p); return c * c * (3 - 2 * c); };
/** Progress of item i of n when they start one after another. `spread` 0: together, near 1: strictly in turn. */
export const stagger = (p: number, i: number, n: number, spread = 0.6) =>
  smooth((p - (n > 1 ? (i / (n - 1)) * spread : 0)) / (1 - spread));
