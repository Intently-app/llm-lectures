/** Lecture 10: making attention cheaper. */
export const formulas: Record<string, string> = {
  'far.bills': String.raw`\text{scores}=\frac{L(L+1)}{2}\qquad \text{cache}\propto L`,
  'far.cache': String.raw`\text{per token and layer}=2\,n_{kv}\,d_h`,
  'far.down': String.raw`c_t=\cx{h_t}\,\cw{W_{down}}`,
  'far.up': String.raw`\ck{k_t}=c_t\,\cw{W_{UK}}\qquad \cv{v_t}=c_t\,\cw{W_{UV}}`,
  'far.fold': String.raw`(c\,\cw{W_{UK}})\cdot\cq{q}=c\cdot(\cq{q}\,\cw{W_{UK}^{\top}})`,
  'far.index': String.raw`I_{t,s}=\sum_j w_{t,j}\,\operatorname{ReLU}(\cq{q_{t,j}}\cdot\ck{k_{s,j}})`,
  'far.top': String.raw`u_t=\operatorname{Attn}\big(h_t,\{c_s: I_{t,s}\in\operatorname{Top\text{-}k}(I_{t,:})\}\big)`,
  'far.work': String.raw`O(L^2)\;\to\;O(Lk)`,
};
