/** What a KV cache saves and what it costs. */
export interface CacheShape { layers: number; kvHeads: number; headDim: number; tokens: number }

export const GPT2 = { layers: 12, kvHeads: 12, headDim: 64, tokens: 1024 };
/** From the published config: 32 layers, 32 query heads sharing 8 key and value heads, 8,192 tokens of context. */
export const LLAMA3_8B = { layers: 32, kvHeads: 8, headDim: 128, tokens: 8192, params: 8_030_261_248 };

/** One key and one value per layer, head and token, in 16-bit numbers. */
export const cacheBytes = (s: CacheShape, bytesPerNumber = 2) => 2 * s.layers * s.kvHeads * s.headDim * s.tokens * bytesPerNumber;

/** Tokens pushed through the model to write n tokens, one run per token, without a cache. */
export const naivePasses = (n: number) => (n * (n + 1)) / 2;
