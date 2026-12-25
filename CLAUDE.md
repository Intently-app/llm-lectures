# LLM lectures

three.js scenes for a long-running video lecture series; the owner narrates. Audience: ML students and engineers.
See README.md for commands and how to add a lecture.

## Rules that keep it working

- **A frame depends only on its channel values.** `create` returns `update(ch)`; never use clocks, `Math.random` or
  state from earlier frames in it. Live playback, scrubbing back and video export all rely on this.
- **Anything that belongs in the video is drawn on the canvas** (`Tag`, `TextAtlas`, `Hud`). HTML is only for the
  presenter's panel.
- **Colours carry meaning across the whole series** (`src/engine/theme.ts`): Q amber, K blue, V pink, scores and
  attention mint, outputs lime, positions cyan, learned weights violet,
  invalid red. Formulas use the same colours.
- **One shape per part of the model** (`src/parts/`, seen side by side at `?lesson=parts`): attention staircase, softmax
  funnel, MLP small network, add ring, norm washer, cache drawers. Never draw one of them as a plain box. A new part needs a
  shape that can be told apart in grey.
- **Brighter means larger**, and the printed number carries the sign (`valueColor`).
- Never show in-between numbers that mean nothing: when a value changes meaning, turn the cell (`flip`) and swap it
  halfway.
- Little text on screen: a title of a few words and one formula. Explanation goes in `notes`.
- Framing: title top left, formula bottom left, `detail` bottom right; keep the subject right of centre.
- `WebGLRenderer` and built-in materials only. three.js still calls `WebGPURenderer` experimental; without custom
  shaders the switch stays small.
- Every number or claim in `notes` is computed, tested in `tests/`, or measured by `tools/export_gpt2.py`
  or `tools/export_series.py`.

## Before saying a scene is done

`npm test`, `npx tsc --noEmit`, then `npm run render -- <lesson> --stills --mid --width 960` and **look at the
images**: overlapping text, objects behind titles, labels hidden by bars. Tests cannot see those.
