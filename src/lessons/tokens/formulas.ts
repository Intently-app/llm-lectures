/** Colour a symbol like its blocks with \cq{…}, \ck{…}, … (see engine/theme.ts). */
export const formulas: Record<string, string> = {
  'tok.map': String.raw`\text{text}\;\longrightarrow\;(i_1,\dots,i_T)\qquad 0\le i_t<50{,}257`,
  'tok.bytes': String.raw`256\text{ possible bytes}`,
  'tok.vocab': String.raw`50{,}257=\underbrace{256}_{\text{bytes}}+\underbrace{50{,}000}_{\text{merges}}+\underbrace{1}_{\text{end of text}}`,
  'tok.train': String.raw`(a,b)^{*}=\arg\max_{(a,b)}\operatorname{count}(a,b)\qquad a,b\;\to\;ab`,
};
