/** Colour a symbol like its blocks with \cq{…}, \ck{…}, … (see engine/theme.ts). */
export const formulas: Record<string, string> = {
  'kv.naive': String.raw`1+2+\dots+n=\frac{n(n+1)}{2}`,
  'kv.same': String.raw`\ck{k_t}=\cx{x_t}\cw{W_K}\qquad \cv{v_t}=\cx{x_t}\cw{W_V}\qquad \cx{x_t}\text{ depends on tokens }\le t`,
  'kv.step': String.raw`\cz{z_t}=\operatorname{softmax}\!\left(\frac{\cq{q_t}\,\ck{K_{\le t}}^{\!\top}}{\sqrt{d_k}}\right)\cv{V_{\le t}}`,
  'kv.saved': String.raw`\frac{n(n+1)}{2}\;\longrightarrow\;n`,
  'kv.mask': String.raw`\cs{A_{ij}}=0\quad\text{for every }j>i`,
  'kv.per': String.raw`\text{work for token }t\;\propto\;t`,
  'kv.size8': String.raw`\text{size}=2\cdot L\cdot n_{\text{kv}}\cdot d_{\text{head}}\cdot T\cdot 1\text{ byte}`,
  'kv.size': String.raw`\text{size}=2\cdot L\cdot n_{\text{kv}}\cdot d_{\text{head}}\cdot T\cdot 2\text{ bytes}`,
};
