/** Colour a symbol like its blocks with \cq{…}, \ck{…}, … (see engine/theme.ts). */
export const formulas: Record<string, string> = {
  'sam.scores': String.raw`\cz{p_i}=\operatorname{softmax}(\cw{W_E}\operatorname{LN}(\cx{x}))_i`,
  'sam.greedy': String.raw`\text{next}=\arg\max_i\;\cz{p_i}`,
  'sam.temp': String.raw`\cz{p_i}=\frac{e^{s_i/\tau}}{\sum_j e^{s_j/\tau}}`,
  'sam.topk': String.raw`\cz{p'_i}=\frac{\cz{p_i}}{\sum_{j\le k}\cz{p_j}}\qquad i\le k`,
  'sam.topp': String.raw`k=\min\Big\{m:\;\sum_{j\le m}\cz{p_j}\ge P\Big\}`,
  'sam.draw': String.raw`u\sim U(0,1)\qquad\text{next}=\min\Big\{i:\;\sum_{j\le i}\cz{p_j}>u\Big\}`,
};
