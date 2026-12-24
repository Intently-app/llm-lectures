/** Colour a symbol like its blocks with \cq{…}, \ck{…}, … (see engine/theme.ts). */
export const formulas: Record<string, string> = {
  'emb.lookup': String.raw`\cx{x_t}=\cw{W_E}[i_t]\qquad \cw{W_E}\in\mathbb{R}^{50{,}257\times 768}`,
  'emb.onehot': String.raw`\cx{x_t}=\mathrm{onehot}(i_t)^{\top}\,\cw{W_E}`,
  'emb.cos': String.raw`\cos(a,b)=\frac{a\cdot b}{\lVert a\rVert\,\lVert b\rVert}`,
  'emb.order': String.raw`\cz{z}=\sum_j \cs{a_j}\,\cv{v_j}`,
  'emb.add': String.raw`\cx{x_t}=\cw{W_E}[i_t]+\cp{W_P}[t]`,
  'emb.path': String.raw`\cp{W_P}\in\mathbb{R}^{1024\times 768}`,
  'emb.rotate': String.raw`\cq{q}_{\cp{m}}=\begin{pmatrix}\cos \cp{m}\theta&-\sin \cp{m}\theta\\ \sin \cp{m}\theta&\cos \cp{m}\theta\end{pmatrix}\cq{q}`,
  'emb.relative': String.raw`\left(R_{\cp{m}}\,\cq{q}\right)\cdot\left(R_{\cp{n}}\,\ck{k}\right)=\cq{q}\cdot R_{\cp{n}-\cp{m}}\,\ck{k}`,
  'emb.theta': String.raw`\theta_i=10000^{-2i/d}`,
  'emb.kernel': String.raw`\cs{s}_{mn}=\sum_i \cq{q}_i\cdot R_{(\cp{n}-\cp{m})\theta_i}\,\ck{k}_i`,
};
