import { formulas as history } from './history/formulas.ts';
import { formulas as tokens } from './tokens/formulas.ts';
import { formulas as embeddings } from './embeddings/formulas.ts';
import { formulas as attention } from './attention/formulas.ts';
import { formulas as softmax } from './softmax/formulas.ts';
import { formulas as heads } from './heads/formulas.ts';
import { formulas as mlp } from './mlp/formulas.ts';
import { formulas as sampling } from './sampling/formulas.ts';
import { formulas as cache } from './cache/formulas.ts';
import { formulas as frontier } from './frontier/formulas.ts';
import { formulas as encoder } from './encoder/formulas.ts';
import { formulas as moe } from './moe/formulas.ts';

/** Every formula on screen, turned into images by tools/build-formulas.ts. */
export const formulas: Record<string, string> = { ...history, ...tokens, ...embeddings, ...attention, ...softmax, ...heads, ...mlp, ...sampling, ...cache, ...frontier, ...encoder, ...moe };
