/** Returns 24 kHz mono, signed 16-bit little-endian PCM without a WAV header. */
export const synthesize: (path: string, text: string, style: number, threads: number) => Promise<ArrayBuffer>;

/** Call after awaiting all pending synthesis jobs. Returned PCM remains valid. */
export const release: () => Promise<void>;
