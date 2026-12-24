import { BufferTarget, CanvasSource, Mp4OutputFormat, Output } from 'mediabunny';
import type { Player } from './player.ts';

export interface ExportOptions { from: number; to: number; width: number; fps: number; hud: boolean; onProgress?: (p: number) => void }

/**
 * Renders frame by frame, not in real time: each frame is drawn for its exact timestamp and handed to
 * the encoder, so a slow computer gives a slow export but never a dropped frame.
 */
export async function exportMp4(player: Player, o: ExportOptions): Promise<ArrayBuffer> {
  const { stage } = player;
  const canvas = stage.renderer.domElement;
  const height = (o.width * 9) / 16;
  const target = new BufferTarget();
  const output = new Output({ format: new Mp4OutputFormat({ fastStart: 'in-memory' }), target });
  const source = new CanvasSource(canvas, { codec: 'avc', bitrate: o.width >= 3840 ? 60e6 : 20e6, keyFrameInterval: 1 });
  output.addVideoTrack(source, { frameRate: o.fps });

  const hud = player.hudVisible;
  player.busy = true;
  player.hudVisible = o.hud;
  stage.setSize(o.width, height, 1, false);
  try {
    await output.start();
    const frames = Math.max(1, Math.round((o.to - o.from) * o.fps));
    for (let f = 0; f < frames; f++) {
      player.renderAt(o.from + f / o.fps);
      await source.add(f / o.fps, 1 / o.fps); // resolves when the encoder wants more
      if (f % 10 === 0) o.onProgress?.(f / frames);
    }
    await output.finalize();
    return target.buffer!;
  } finally {
    player.hudVisible = hud;
    player.busy = false;
  }
}

export function download(data: ArrayBuffer | Blob, name: string) {
  const url = URL.createObjectURL(data instanceof Blob ? data : new Blob([data], { type: 'video/mp4' }));
  const a = document.createElement('a');
  a.href = url; a.download = name; a.click();
  setTimeout(() => URL.revokeObjectURL(url), 60_000);
}
