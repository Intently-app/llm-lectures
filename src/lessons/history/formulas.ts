/** Colour a symbol like its blocks with \cq{…}, \ck{…}, … (see engine/theme.ts). */
export const formulas: Record<string, string> = {
  'old.ask': String.raw`P(\cz{\text{next word}}\mid\text{words so far})`,
  'old.count': String.raw`P(\cz{w}\mid c)=\frac{\text{count}(c,\,w)}{\text{count}(c)}`,
  'old.table': String.raw`\text{possible contexts}=50{,}257^{\,n}`,
  'old.cnn': String.raw`\text{words seen}=1+2L`,
  'old.rnn': String.raw`h_t=\tanh(\cw{W}h_{t-1}+\cw{U}x_t+b)`,
  'old.toy': String.raw`h_{\text{new}}=\tanh(0.6\,h_{\text{old}}+x)`,
  'old.toygrad': String.raw`\frac{\partial h_t}{\partial h_1}=\prod_{i=2}^{t}0.6\,(1-h_i^2)`,
  'old.gate': String.raw`f_t=\sigma(\cw{W_f}[h_{t-1},x_t]+b_f)`,
  'old.score': String.raw`\cs{s_i}=\cq{q}\cdot h_i`,
  'old.grad': String.raw`\frac{\partial h_t}{\partial h_{t-k}}=\prod_{i=t-k+1}^{t}\frac{\partial h_i}{\partial h_{i-1}}`,
  'old.lstm': String.raw`c_t=f_t\odot c_{t-1}+i_t\odot\tilde c_t\qquad h_t=o_t\odot\tanh(c_t)`,
  'old.seq': String.raw`\text{sentence}\;\to\;\text{one vector}\;\to\;\text{translation}`,
  'old.att': String.raw`\text{context}_t=\sum_i \cs{\alpha_{ti}}\,h_i`,
  'old.par': String.raw`n\text{ steps in a row}\;\longrightarrow\;1\text{ step at once}`,
  'old.pairs': String.raw`\text{pairs}=\frac{n(n+1)}{2}`,
};
