/** Colour a symbol like its blocks with \cq{…}, \ck{…}, … (see engine/theme.ts). */
export const formulas: Record<string, string> = {
  'soft.goal': String.raw`x\in\mathbb{R}^{n}\;\longrightarrow\;p_i\ge 0,\quad\sum_i p_i=1`,
  'soft.naive': String.raw`p_i\overset{?}{=}\frac{x_i}{\sum_j x_j}\qquad\cbad{\text{negative scores give negative shares}}`,
  'soft.square': String.raw`p_i\overset{?}{=}\frac{x_i^2}{\sum_j x_j^2}`,
  'soft.zero': String.raw`\sum_{j\,\text{visible}}p_j<1\qquad\cbad{\text{no longer a distribution}}`,
  'soft.base': String.raw`2^{x}=e^{x\ln 2}=e^{x/1.44}`,
  'soft.exp': String.raw`x_i\;\longmapsto\;e^{x_i}>0\qquad \frac{e^{a}}{e^{b}}=e^{a-b}`,
  'soft.sum': String.raw`\sum_j e^{x_j}`,
  'soft.full': String.raw`p_i=\frac{e^{x_i}}{\sum_j e^{x_j}}`,
  'soft.shift': String.raw`\operatorname{softmax}(x+c)=\operatorname{softmax}(x)\qquad\text{so compute}\quad e^{x_i-\max_j x_j}`,
  'soft.temp': String.raw`p_i=\frac{e^{x_i/\tau}}{\sum_j e^{x_j/\tau}}`,
  'soft.mask': String.raw`x_i=\cbad{-\infty}\;\Rightarrow\;e^{x_i}=0\;\Rightarrow\;p_i=0\text{ exactly}`,
  'soft.jac': String.raw`J_{ij}=\frac{\partial p_i}{\partial x_j}=p_i(\delta_{ij}-p_j)\qquad p\to\text{one-hot}\;\Rightarrow\;J\to 0`,
};
