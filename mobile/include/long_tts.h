#ifndef LONG_TTS_H
#define LONG_TTS_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

#define LONG_TTS_SAMPLE_RATE 24000
typedef struct long_tts long_tts;

/* Load one .bin from a local filesystem path, using 1–4 CPU threads.
 * On failure, returns NULL. The path may be released after this call. */
long_tts *long_tts_open(const char *path, int threads);

/* UTF-8 Mandarin, one short sentence (up to 512 bytes), style 0 through 7.
 * Returns 0 on success. The caller owns *pcm (signed 16-bit mono).
 * The same instance serializes concurrent synthesis calls. */
int long_tts_synthesize(long_tts *engine, const char *utf8, int style,
                        int16_t **pcm, size_t *samples);
void long_tts_free(int16_t *pcm);
/* Wait for all calls on this handle to finish before closing it. */
void long_tts_close(long_tts *engine);
/* Thread-local message, valid until the next open/synthesize on this thread. */
const char *long_tts_error(void);

#ifdef __cplusplus
}
#endif
#endif
