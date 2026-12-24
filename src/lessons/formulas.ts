/** Every formula on screen. \cq{…}, \ck{…}, … colour a symbol like its blocks (see engine/theme.ts). */
export const formulas: Record<string, string> = {
  // Attention
  'attn.x': String.raw`\cx{X}\in\mathbb{R}^{T\times d}\qquad T=5,\; d=4`,
  'attn.proj': String.raw`\cq{Q}=\cx{X}\,\cw{W_Q}\qquad \ck{K}=\cx{X}\,\cw{W_K}\qquad \cv{V}=\cx{X}\,\cw{W_V}`,
  'attn.projOne': String.raw`\cq{Q_{ij}}=\sum_{n=1}^{d}\cx{X_{in}}\,\cw{(W_Q)_{nj}}`,
  'attn.dot': String.raw`\cs{S_{ij}}=\cq{q_i}\cdot\ck{k_j}=\sum_{n=1}^{d_k}\cq{Q_{in}}\,\ck{K_{jn}}`,
  'attn.scores': String.raw`\cs{S}=\cq{Q}\,\ck{K}^{\top}\in\mathbb{R}^{T\times T}`,
  'attn.scale': String.raw`\cs{S}\leftarrow\frac{\cq{Q}\,\ck{K}^{\top}}{\sqrt{d_k}}\qquad \operatorname{Var}(\cq{q}\cdot\ck{k})=d_k\;\text{ for independent, zero-mean, unit-variance entries}`,
  'attn.mask': String.raw`\cs{S_{ij}}\leftarrow \cbad{-\infty}\quad\text{for } j>i`,
  'attn.soft': String.raw`\cs{A}=\operatorname{softmax}\!\left(\frac{\cq{Q}\,\ck{K}^{\top}}{\sqrt{d_k}}+M\right)\qquad \sum_j \cs{A_{ij}}=1`,
  'attn.mix': String.raw`\cz{z_i}=\sum_{j\le i}\cs{A_{ij}}\,\cv{v_j}`,
  'attn.full': String.raw`\cz{Z}=\operatorname{softmax}\!\left(\frac{\cq{Q}\,\ck{K}^{\top}}{\sqrt{d_k}}+M\right)\cv{V}`,
  // Softmax
  'soft.goal': String.raw`x\in\mathbb{R}^{n}\;\longrightarrow\;p_i\ge 0,\quad\sum_i p_i=1`,
  'soft.naive': String.raw`p_i\overset{?}{=}\frac{x_i}{\sum_j x_j}\qquad\cbad{\text{negative scores give negative shares}}`,
  'soft.exp': String.raw`x_i\;\longmapsto\;e^{x_i}>0\qquad \frac{e^{a}}{e^{b}}=e^{a-b}`,
  'soft.sum': String.raw`\sum_j e^{x_j}`,
  'soft.full': String.raw`p_i=\frac{e^{x_i}}{\sum_j e^{x_j}}`,
  'soft.shift': String.raw`\operatorname{softmax}(x+c)=\operatorname{softmax}(x)\qquad\text{so compute}\quad e^{x_i-\max_j x_j}`,
  'soft.temp': String.raw`p_i=\frac{e^{x_i/\tau}}{\sum_j e^{x_j/\tau}}`,
  'soft.mask': String.raw`x_i=\cbad{-\infty}\;\Rightarrow\;e^{x_i}=0\;\Rightarrow\;p_i=0\text{ exactly}`,
  'soft.jac': String.raw`J_{ij}=\frac{\partial p_i}{\partial x_j}=p_i(\delta_{ij}-p_j)\qquad p\to\text{one-hot}\;\Rightarrow\;J\to 0`,
  // Heads
  'heads.split': String.raw`(T,\,768)\;\to\;(T,\,12,\,64)\;\to\;(12,\,T,\,64)`,
  'heads.each': String.raw`\cs{A^{(h)}}=\operatorname{softmax}\!\left(\frac{\cq{Q^{(h)}}\ck{K^{(h)}}^{\top}}{\sqrt{64}}+M\right)`,
  'heads.concat': String.raw`\operatorname{MHA}(\cx{X})=\left[\,\cz{Z^{(1)}}\,\Vert\,\cdots\,\Vert\,\cz{Z^{(12)}}\right]\cw{W_O}`,
};
