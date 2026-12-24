/** Colour a symbol like its blocks with \cq{…}, \ck{…}, … (see engine/theme.ts). */
export const formulas: Record<string, string> = {
  'mlp.block': String.raw`\cx{x}\leftarrow \cx{x}+\cs{\operatorname{Attn}}(\operatorname{LN}(\cx{x}))\qquad \cx{x}\leftarrow \cx{x}+\cw{\operatorname{MLP}}(\operatorname{LN}(\cx{x}))`,
  'mlp.sum': String.raw`\cx{x_{12}}=\cx{x_0}+\sum_{\ell=0}^{11}\left(\cs{a_\ell}+\cw{m_\ell}\right)`,
  'mlp.full': String.raw`\operatorname{MLP}(\cx{x})=\cw{W_2}\,\operatorname{GELU}(\cw{W_1}\cx{x}+\cw{b_1})+\cw{b_2}`,
  'mlp.norm': String.raw`\operatorname{LN}(x)=g\odot\frac{x-\mu}{\sigma}+b`,
  'mlp.linear': String.raw`W_2\,(W_1x)=(W_2W_1)\,x`,
  'mlp.gelu': String.raw`\operatorname{GELU}(x)=x\,\Phi(x)`,
  'mlp.lens': String.raw`\cz{p_\ell}=\operatorname{softmax}\left(\cw{W_E}\operatorname{LN}(\cx{x_\ell})\right)`,
  'mlp.params': String.raw`\underbrace{4d^2}_{\text{attention}}\qquad\underbrace{2\cdot d\cdot 4d=8d^2}_{\text{MLP}}`,
};
