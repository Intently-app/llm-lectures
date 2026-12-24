/** Colour a symbol like its blocks with \cq{…}, \ck{…}, … (see engine/theme.ts). */
export const formulas: Record<string, string> = {
  'heads.split': String.raw`(T,\,768)\;\to\;(T,\,12,\,64)\;\to\;(12,\,T,\,64)`,
  'heads.each': String.raw`\cs{A^{(h)}}=\operatorname{softmax}\!\left(\frac{\cq{Q^{(h)}}\ck{K^{(h)}}^{\top}}{\sqrt{64}}+M\right)`,
  'heads.concat': String.raw`\operatorname{MHA}(\cx{X})=\left[\,\cz{Z^{(1)}}\,\Vert\,\cdots\,\Vert\,\cz{Z^{(12)}}\right]\cw{W_O}`,
};
