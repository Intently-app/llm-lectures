/** Colour a symbol like its blocks with \cq{…}, \ck{…}, … (see engine/theme.ts). */
export const formulas: Record<string, string> = {
  'mlp.block': String.raw`\cx{x}\leftarrow \cx{x}+\cs{\operatorname{Attn}}(\operatorname{LN}(\cx{x}))\qquad \cx{x}\leftarrow \cx{x}+\cw{\operatorname{MLP}}(\operatorname{LN}(\cx{x}))`,
  'mlp.sum': String.raw`\cx{x_{12}}=\cx{x_0}+\sum_{\ell=0}^{11}\left(\cs{a_\ell}+\cw{m_\ell}\right)`,
  'mlp.full': String.raw`\operatorname{MLP}(\cx{x})=\operatorname{GELU}(\cx{x}\,\cw{W_1}+\cw{b_1})\,\cw{W_2}+\cw{b_2}`,
  'mlp.read': String.raw`h_n=\cx{x}\cdot\cw{w^{\text{read}}_n}+\cw{b_n}`,
  'mlp.gate': String.raw`a_n=\operatorname{GELU}(h_n)`,
  'mlp.write': String.raw`\cz{y}=\sum_n a_n\,\cw{w^{\text{write}}_n}`,
  'mlp.norm': String.raw`\operatorname{LN}(x)=g\odot\frac{x-\mu}{\sigma}+b`,
  'mlp.linear': String.raw`(x\,W_1)\,W_2=x\,(W_1W_2)`,
  'mlp.gelu': String.raw`\operatorname{GELU}(x)=x\,\Phi(x)`,
  'mlp.lens': String.raw`\cz{p_\ell}=\operatorname{softmax}\left(\operatorname{LN}(\cx{x_\ell})\,\cw{W_E^{\top}}\right)`,
  'mlp.params': String.raw`\underbrace{4d^2}_{\text{attention}}\qquad\underbrace{2\cdot d\cdot 4d=8d^2}_{\text{MLP}}`,
};
