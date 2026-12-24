/** One colour per idea, the same in every lecture, in the 3D objects and in the formulas. */
export const theme = {
  bg: '#0b0d11',
  ink: '#eef1f5',
  mute: '#8d97a8',
  x: '#c3ccda', // embeddings / the residual stream
  w: '#9a86ff', // learned weights
  q: '#ffb238', // queries
  k: '#3e9bff', // keys
  v: '#f0619a', // values
  s: '#5fe0b7', // scores and attention weights
  z: '#b6e34b', // outputs
  p: '#56d4f0', // positions
  bad: '#e2574c', // masked, invalid, overflow
} as const;
export type Hue = keyof typeof theme;

/** Categorical colours for "which token is this bar". */
export const tokenHues = ['#c3ccda', '#ffb238', '#3e9bff', '#f0619a', '#5fe0b7'];

export const fonts = {
  title: '"Instrument Sans Variable", system-ui, sans-serif',
  mono: '"IBM Plex Mono", ui-monospace, monospace',
};
