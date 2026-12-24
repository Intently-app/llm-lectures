/** Colour a symbol like its blocks with \cq{…}, \ck{…}, … (see engine/theme.ts). */
export const formulas: Record<string, string> = {
  'attn.x': String.raw`\cx{X}\in\mathbb{R}^{T\times d}\qquad T=5,\; d=4`,
  'attn.proj': String.raw`\cq{Q}=\cx{X}\,\cw{W_Q}\qquad \ck{K}=\cx{X}\,\cw{W_K}\qquad \cv{V}=\cx{X}\,\cw{W_V}`,
  'attn.projOne': String.raw`\cq{Q_{ij}}=\sum_{n=1}^{d}\cx{X_{in}}\,\cw{(W_Q)_{nj}}`,
  'attn.angle': String.raw`\cq{q}\cdot\ck{k}=\lVert\cq{q}\rVert\,\lVert\ck{k}\rVert\cos\theta`,
  'attn.keyOne': String.raw`\ck{K_{ij}}=\sum_{n=1}^{d}\cx{X_{in}}\,\cw{(W_K)_{nj}}`,
  'attn.dot': String.raw`\cs{S_{ij}}=\cq{q_i}\cdot\ck{k_j}=\sum_{n=1}^{d_k}\cq{Q_{in}}\,\ck{K_{jn}}`,
  'attn.scores': String.raw`\cs{S}=\cq{Q}\,\ck{K}^{\top}\in\mathbb{R}^{T\times T}`,
  'attn.scale': String.raw`\cs{S}\leftarrow\frac{\cq{Q}\,\ck{K}^{\top}}{\sqrt{d_k}}\qquad \operatorname{Var}(\cq{q}\cdot\ck{k})=d_k\;\text{ for independent, zero-mean, unit-variance entries}`,
  'attn.mask': String.raw`\cs{S_{ij}}\leftarrow \cbad{-\infty}\quad\text{for } j>i`,
  'attn.soft': String.raw`\cs{A}=\operatorname{softmax}\!\left(\frac{\cq{Q}\,\ck{K}^{\top}}{\sqrt{d_k}}+M\right)\qquad \sum_j \cs{A_{ij}}=1`,
  'attn.mix': String.raw`\cz{z_i}=\sum_{j\le i}\cs{A_{ij}}\,\cv{v_j}`,
  'attn.full': String.raw`\cz{Z}=\operatorname{softmax}\!\left(\frac{\cq{Q}\,\ck{K}^{\top}}{\sqrt{d_k}}+M\right)\cv{V}`,
};
