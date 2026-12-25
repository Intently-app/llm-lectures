/** Lecture 12: mixture of experts. Row vectors, as everywhere in the series. */
export const formulas: Record<string, string> = {
  'moe.route': String.raw`s=\cx{x}\,\cw{W_g}`,
  'moe.gate': String.raw`g=\operatorname{softmax}\left(\text{top-}k(s)\right)`,
  'moe.mix': String.raw`\cz{y}=\sum_{i\,\in\,\text{top-}k} g_i\,E_i(\cx{x})`,
  'moe.count': String.raw`\text{active}=\text{total}-(n-k)\times\text{one expert}`,
  'moe.balance': String.raw`L=\alpha\,n\sum_{i=1}^{n} f_i\,P_i`,
};
