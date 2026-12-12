#ifndef UTILS_H
#define UTILS_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

[[noreturn]] void fail(const char * what);
#define must(ok, what) ((ok) ? (void)0 : fail(what))
const char * guarded(void (* run)(void * context), void * context);
const char * option(const char * const * options, const char * key,
                    const char * fallback);
bool option_listed(const char * known, const char * word, size_t n);
const char * option_unknown(const char * const * options,
                            const char * known);
double seconds(void);
const uint8_t * file_map(const char * path, size_t * size);
uint8_t * file_shared(const char * path, size_t size);
void file_unmap(const uint8_t * data, size_t size);
bool model_path(char * path, size_t size, const char * pack);
float * floats(size_t count);
float dot_product(const float * a, const float * b, int32_t n);

struct keyed {
    const float * keys;
    const float * values;
    int32_t key_step;
    int32_t value_step;
    int32_t key_size;
    int32_t value_size;
};

void attend_keyed(const struct keyed * k, float * o, const float * q,
                  int32_t count, float * score);

struct safetensors {
    const uint8_t * file;
    size_t size;
    const char * header;
    size_t header_size;
};

bool safetensors_open(struct safetensors * s, const char * path);
const uint8_t * safetensors_find(const struct safetensors * s,
                                 const char * name, const char * dtype,
                                 size_t * bytes);
uint32_t le16(const uint8_t * p);
uint32_t le32(const uint8_t * p);
uint64_t le64(const uint8_t * p);
float half_float(const uint8_t * p);
bool json_unescape(const char * begin, const char * end, char * out,
                   size_t capacity);
const char * json_close(const char * begin, const char * end);
const char * json_skip(const char * value, const char * end);
const char * json_after(const char * close, const char * end);
const char * json_member(const char * object, const char * end,
                         const char * key);
int32_t wav_samples(const uint8_t * data, size_t size, float ** samples);
bool wav_write(const char * path, const float * samples, int32_t count,
               int32_t rate);

#endif
