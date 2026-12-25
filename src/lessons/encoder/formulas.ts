/** Lecture 11: the encoder and the decoder. */
export const formulas: Record<string, string> = {
  'enc.self': String.raw`A=\operatorname{softmax}\left(\dfrac{\cq{Q}\,\ck{K}^{\top}}{\sqrt{d_k}}\right)\quad\text{no mask}`,
  'enc.row': String.raw`A=\operatorname{softmax}\left(\dfrac{\cq{Q}\,\ck{K}^{\top}}{\sqrt{d_k}}\right)`,
  'enc.memory': String.raw`\ck{K}=H_{enc}\,\cw{W_K}\qquad \cv{V}=H_{enc}\,\cw{W_V}`,
  'enc.cross': String.raw`\cz{C}=\operatorname{softmax}\left(\dfrac{\cq{Q_{dec}}\,\ck{K_{enc}}^{\top}}{\sqrt{d_k}}\right)\cv{V_{enc}}`,
};
