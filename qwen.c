#include "transformer.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { DIM = 1024, LAYERS = 24, HEADS = 8, GROUPS = 2, HEAD = 256, ROT = 64,
       FFN = 3584, VOCAB = 248320, STATE = 128, SCANS = 16, KEY = 2048,
       VALUE = 2048, CONV = 6144, KERNEL = 4, INTERVAL = 4,
       END_OF_TEXT = 248044, IM_END = 248046, THINK_END = 248069,
       SCRIPT = 4096 };

static const float eps = 1e-6f;

static const char * const think_script =
    "\"They ask\" S \" I think\" S{1,%d} \"\\n</think>\\n\\n\" %s";

static const char tools_close[] =
    "\n</tools>\n\nIf you choose to call a function ONLY reply in the "
    "following format with NO suffix:\n\n<tool_call>\n"
    "<function=example_function_name>\n<parameter=example_parameter_1>\n"
    "value_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the "
    "value for the second parameter\nthat can span\nmultiple lines\n"
    "</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n"
    "- Function calls MUST follow the specified format: an inner "
    "<function=...></function> block must be nested within "
    "<tool_call></tool_call> XML tags\n- Required parameters MUST be "
    "specified\n- You may provide optional reasoning for your function "
    "call in natural language BEFORE the function call, but NOT after\n"
    "- If there is no function call available, answer the question like "
    "normal with your current knowledge and do not tell the user about "
    "function calls\n</IMPORTANT>";

struct layer {
    const float * attn_norm;
    struct ffn ffn;
    struct matrix qkv;
    struct matrix z;
    struct matrix beta;
    struct matrix alpha;
    struct matrix out;
    const float * conv_w;
    const float * dt;
    const float * a;
    const float * scan_norm;
    struct matrix q;
    struct matrix k;
    struct matrix v;
    const float * q_norm;
    const float * k_norm;
    float * keys;
    float * values;
    float * state;
    float * conv;
};

struct qwen {
    struct talker t;
    struct layer layers[LAYERS];
    const uint8_t * embed;
    const float * output_norm;
    struct matrix output;
    float rope_rate[ROT / 2];
    float last[DIM];
};

static bool recurrent(int32_t l) {
    return (l + 1) % INTERVAL != 0;
}

static void layer_open(struct qwen * self, int32_t l) {
    struct gguf * g = &self->t.gguf;
    struct layer * m = &self->layers[l];
    const size_t cache = (size_t)self->t.chat.context * GROUPS * HEAD;
    m->attn_norm = gguf_tensor(g, "blk.%d.attn_norm.weight", l);
    m->ffn.norm = gguf_tensor(g, "blk.%d.post_attention_norm.weight", l);
    m->ffn.up = gguf_matrix(g, "blk.%d.ffn_up.weight", l);
    m->ffn.gate = gguf_matrix(g, "blk.%d.ffn_gate.weight", l);
    m->ffn.down = gguf_matrix(g, "blk.%d.ffn_down.weight", l);
    if (recurrent(l)) {
        m->qkv = gguf_matrix(g, "blk.%d.attn_qkv.weight", l);
        m->z = gguf_matrix(g, "blk.%d.attn_gate.weight", l);
        m->beta = gguf_matrix(g, "blk.%d.ssm_beta.weight", l);
        m->alpha = gguf_matrix(g, "blk.%d.ssm_alpha.weight", l);
        m->out = gguf_matrix(g, "blk.%d.ssm_out.weight", l);
        m->conv_w = gguf_tensor(g, "blk.%d.ssm_conv1d.weight", l);
        m->dt = gguf_tensor(g, "blk.%d.ssm_dt.bias", l);
        m->a = gguf_tensor(g, "blk.%d.ssm_a", l);
        m->scan_norm = gguf_tensor(g, "blk.%d.ssm_norm.weight", l);
        m->state = floats((size_t)SCANS * STATE * STATE);
        m->conv = floats((size_t)CONV * (KERNEL - 1));
    } else {
        m->q = gguf_matrix(g, "blk.%d.attn_q.weight", l);
        m->k = gguf_matrix(g, "blk.%d.attn_k.weight", l);
        m->v = gguf_matrix(g, "blk.%d.attn_v.weight", l);
        m->out = gguf_matrix(g, "blk.%d.attn_output.weight", l);
        m->q_norm = gguf_tensor(g, "blk.%d.attn_q_norm.weight", l);
        m->k_norm = gguf_tensor(g, "blk.%d.attn_k_norm.weight", l);
        m->keys = floats(cache);
        m->values = floats(cache);
    }
}

static float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static float softplus(float x) {
    return fmaxf(x, 0.0f) + log1pf(expf(-fabsf(x)));
}

static void unit(float * x, int32_t rows, int32_t n) {
    for (int32_t r = 0; r < rows; r++) {
        float * row = x + r * n;
        const float gain = 1.0f / sqrtf(dot_product(row, row, n) + eps);
        for (int32_t i = 0; i < n; i++) {
            row[i] *= gain;
        }
    }
}

static void convolve(struct qwen * self, float * y, const float * x,
                     const struct layer * m, bool wide) {
    for (int32_t c = 0; c < CONV; c++) {
        const float * w = m->conv_w + c * KERNEL;
        float sum = x[c] * w[KERNEL - 1];
        for (int32_t j = 0; j < KERNEL - 1; j++) {
            sum += m->conv[j * CONV + c] * w[j];
        }
        y[c] = sum;
    }
    silu_all(self->t.gguf.backend, y, CONV, wide);
    memmove(m->conv, m->conv + CONV,
            (size_t)CONV * (KERNEL - 2) * sizeof(float));
    memcpy(m->conv + (KERNEL - 2) * CONV, x, CONV * sizeof(float));
}

static void delta(float * o, const float * q, const float * k,
                  const float * v, float * s, float decay, float beta) {
    float sk[STATE] = { 0 };
    float d[STATE];
    for (int32_t i = 0; i < STATE; i++) {
        float * row = s + i * STATE;
        for (int32_t j = 0; j < STATE; j++) {
            row[j] *= decay;
            sk[j] += row[j] * k[i];
        }
    }
    for (int32_t j = 0; j < STATE; j++) {
        d[j] = beta * (v[j] - sk[j]);
        o[j] = 0.0f;
    }
    for (int32_t i = 0; i < STATE; i++) {
        float * row = s + i * STATE;
        const float qi = q[i] / sqrtf((float)STATE);
        for (int32_t j = 0; j < STATE; j++) {
            row[j] += k[i] * d[j];
            o[j] += row[j] * qi;
        }
    }
}

static void scan_row(struct qwen * self, float * o, float * conv,
                     const float * mixed, const float * alpha,
                     const float * beta, const struct layer * m, bool wide) {
    convolve(self, conv, mixed, m, wide);
    unit(conv, SCANS, STATE);
    unit(conv + KEY, SCANS, STATE);
    for (int32_t h = 0; h < SCANS; h++) {
        delta(o + h * STATE, conv + h * STATE, conv + KEY + h * STATE,
              conv + 2 * KEY + h * STATE, m->state + h * STATE * STATE,
              expf(softplus(alpha[h] + m->dt[h]) * m->a[h]),
              sigmoid(beta[h]));
    }
    rms_norm(o, o, m->scan_norm, SCANS, STATE, eps);
}

static void scan(struct qwen * self, float * y, const float * x,
                 const struct layer * m, int32_t rows) {
    struct gguf * g = &self->t.gguf;
    float * mixed = floats((size_t)rows * CONV);
    float * conv = floats(CONV);
    float * z = floats((size_t)rows * VALUE);
    float * o = floats((size_t)rows * VALUE);
    float * beta = floats((size_t)rows * SCANS);
    float * alpha = floats((size_t)rows * SCANS);
    gguf_linear(g, mixed, x, &m->qkv, CONV, DIM, rows);
    gguf_linear(g, z, x, &m->z, VALUE, DIM, rows);
    gguf_linear(g, beta, x, &m->beta, SCANS, DIM, rows);
    gguf_linear(g, alpha, x, &m->alpha, SCANS, DIM, rows);
    for (int32_t r = 0; r < rows; r++) {
        scan_row(self, o + r * VALUE, conv, mixed + r * CONV,
                 alpha + r * SCANS, beta + r * SCANS, m, rows > 1);
    }
    silu_all(g->backend, z, rows * VALUE, rows > 1);
    for (int32_t i = 0; i < rows * VALUE; i++) {
        o[i] *= z[i];
    }
    gguf_linear(g, y, o, &m->out, DIM, VALUE, rows);
    free(mixed);
    free(conv);
    free(z);
    free(o);
    free(beta);
    free(alpha);
}

static void attention(struct qwen * self, float * y, const float * x,
                      const struct layer * m, int32_t rows) {
    struct gguf * g = &self->t.gguf;
    const int32_t wide = HEADS * HEAD;
    float * both = floats((size_t)rows * 2 * wide);
    float * q = floats((size_t)rows * wide);
    float * mix = floats((size_t)rows * wide);
    float * k = m->keys + self->t.row * GROUPS * HEAD;
    const struct attention a = {
        .backend = g->backend, .keys = m->keys, .values = m->values,
        .heads = HEADS, .groups = GROUPS, .head = HEAD
    };
    gguf_linear(g, both, x, &m->q, 2 * wide, DIM, rows);
    gguf_linear(g, k, x, &m->k, GROUPS * HEAD, DIM, rows);
    gguf_linear(g, m->values + self->t.row * GROUPS * HEAD, x, &m->v,
                GROUPS * HEAD, DIM, rows);
    for (int32_t j = 0; j < rows * HEADS; j++) {
        memcpy(q + j * HEAD, both + j * 2 * HEAD, HEAD * sizeof(float));
    }
    rms_norm(q, q, m->q_norm, rows * HEADS, HEAD, eps);
    rms_norm(k, k, m->k_norm, rows * GROUPS, HEAD, eps);
    for (int32_t r = 0; r < rows; r++) {
        rope_turn(q + r * wide, self->rope_rate, HEADS, HEAD, ROT / 2,
                  self->t.position + r);
        rope_turn(k + r * GROUPS * HEAD, self->rope_rate, GROUPS, HEAD,
                  ROT / 2, self->t.position + r);
    }
    chat_attend(&a, mix, q, self->t.row, rows);
    for (int32_t j = 0; j < rows * HEADS; j++) {
        for (int32_t i = 0; i < HEAD; i++) {
            mix[j * HEAD + i] *= sigmoid(both[j * 2 * HEAD + HEAD + i]);
        }
    }
    gguf_linear(g, y, mix, &m->out, DIM, wide, rows);
    free(both);
    free(q);
    free(mix);
}

static void forward(void * engine, const int32_t * tokens, int32_t rows,
                    int32_t position, int32_t row) {
    struct qwen * self = engine;
    const size_t size = (size_t)rows * DIM;
    self->t.position = position;
    self->t.row = row;
    float * x = floats(3 * size);
    float * n = x + size;
    float * y = n + size;
    for (int32_t r = 0; r < rows; r++) {
        gguf_row(x + r * DIM, self->embed, tokens[r], DIM, GGUF_Q8_0);
    }
    for (int32_t l = 0; l < LAYERS; l++) {
        const struct layer * m = &self->layers[l];
        rms_norm(n, x, m->attn_norm, rows, DIM, eps);
        if (recurrent(l)) {
            scan(self, y, n, m, rows);
        } else {
            attention(self, y, n, m, rows);
        }
        for (size_t i = 0; i < size; i++) {
            x[i] += y[i];
        }
        swiglu_feed(&self->t.gguf, x, &m->ffn, DIM, FFN, eps, rows);
    }
    rms_norm(self->last, x + size - DIM, self->output_norm, 1, DIM, eps);
    free(x);
}

static void state_shift(void * engine, int32_t keep, int32_t count,
                        int32_t rows) {
    struct qwen * self = engine;
    const size_t row = (size_t)GROUPS * HEAD * sizeof(float);
    for (int32_t l = 0; l < LAYERS; l++) {
        float * k = self->layers[l].keys;
        float * v = self->layers[l].values;
        if (k != NULL) {
            memmove(k + keep * GROUPS * HEAD,
                    k + (keep + count) * GROUPS * HEAD,
                    (size_t)(rows - keep - count) * row);
            memmove(v + keep * GROUPS * HEAD,
                    v + (keep + count) * GROUPS * HEAD,
                    (size_t)(rows - keep - count) * row);
        }
    }
}

static size_t state_bytes(void) {
    return ((size_t)SCANS * STATE * STATE + CONV * (KERNEL - 1)) *
           sizeof(float);
}

static void state_save(void * engine, uint8_t * to) {
    const struct qwen * self = engine;
    const size_t state = (size_t)SCANS * STATE * STATE * sizeof(float);
    uint8_t * at = to;
    for (int32_t l = 0; l < LAYERS; l++) {
        if (recurrent(l)) {
            memcpy(at, self->layers[l].state, state);
            memcpy(at + state, self->layers[l].conv, state_bytes() - state);
            at += state_bytes();
        }
    }
    memcpy(at, self->last, sizeof self->last);
}

static void state_load(void * engine, const uint8_t * from) {
    struct qwen * self = engine;
    const size_t state = (size_t)SCANS * STATE * STATE * sizeof(float);
    const uint8_t * at = from;
    for (int32_t l = 0; l < LAYERS; l++) {
        if (recurrent(l) && from != NULL) {
            memcpy(self->layers[l].state, at, state);
            memcpy(self->layers[l].conv, at + state, state_bytes() - state);
            at += state_bytes();
        } else if (recurrent(l)) {
            memset(self->layers[l].state, 0, state);
            memset(self->layers[l].conv, 0, state_bytes() - state);
        }
    }
    if (from != NULL) {
        memcpy(self->last, at, sizeof self->last);
    }
}

static const struct format format = {
    .start = "", .open = "<|im_start|>", .middle = "\n",
    .close = "<|im_end|>\n", .reply = "<|im_start|>assistant\n",
    .plain = "<think>\n\n</think>\n\n", .think = "<think>\n",
    .tools_open = "# Tools\n\nYou have access to the following "
                  "functions:\n\n<tools>",
    .tools_close = tools_close, .trim = true
};

static void qwen_reset(struct llm * llm) {
    talker_reset((struct talker *)llm, &format);
}

static void qwen_message(struct llm * llm, const char * role,
                         const char * content) {
    struct talker * t = (struct talker *)llm;
    if (!talker_tools(t, role, content)) {
        chat_message(&t->chat, &t->gguf, &format, role, content, t->tools);
    }
}

static bool going(const struct chat * c, const struct turn * turn,
                  int32_t count, int32_t token) {
    return count < turn->limit && c->fed_count < c->context && token >= 0 &&
           token != IM_END && token != END_OF_TEXT &&
           (turn->alive == NULL || turn->alive(turn->who));
}

static int32_t generate(struct qwen * self, struct turn * turn, char * text,
                        int32_t capacity) {
    struct chat * c = &self->t.chat;
    struct sampler * s = malloc(sizeof *s);
    float * logits = floats(VOCAB);
    bool thought = turn->think > 0;
    int32_t size = 0;
    int32_t noted = 0;
    int32_t count = 0;
    must(s != NULL, "memory");
    int32_t token = sampler_open(s, &self->t.gguf, c, turn) ? 0 : -1;
    while (going(c, turn, count, token)) {
        gguf_linear(&self->t.gguf, logits, self->last, &self->output, VOCAB,
                    DIM, 1);
        token = sampler_next(s, logits);
        if (going(c, turn, count, token) && !thought) {
            size = gguf_text(&self->t.gguf, text, size, capacity, token);
            text[size] = 0;
            if (turn->said != NULL) {
                turn->said(turn->who, text, size);
            }
        } else if (going(c, turn, count, token) && turn->thought != NULL &&
                   token != THINK_END) {
            noted = gguf_text(&self->t.gguf, turn->thought, noted,
                              turn->thought_capacity, token);
            turn->thought[noted] = 0;
        }
        if (going(c, turn, count, token)) {
            thought = thought && token != THINK_END;
            chat_took(c, token);
        }
        count++;
    }
    text[size] = 0;
    free(logits);
    free(s);
    return count;
}

static int32_t qwen_reply(struct llm * llm, char * text, int32_t capacity,
                          struct turn * turn) {
    struct qwen * self = (struct qwen *)llm;
    struct chat * c = &self->t.chat;
    struct turn scripted = *turn;
    char script[SCRIPT];
    int32_t reply_at = 0;
    const char * given = turn->script != NULL ? turn->script : "*";
    if (turn->think > 0 && strstr(given, "</think>") == NULL) {
        snprintf(script, sizeof script, think_script, turn->think, given);
        scripted.script = script;
    }
    text[0] = 0;
    const bool fed = talker_fed(&self->t, turn, &format, turn->think > 0,
                                &reply_at);
    const int32_t count = fed ? generate(self, &scripted, text, capacity) :
                          0;
    const size_t lead = strspn(text, " \t\r\n");
    memmove(text, text + lead, strlen(text + lead) + 1);
    if (fed) {
        c->pending_count = reply_at;
        chat_content(c, &self->t.gguf, &format, text);
        chat_special(c, &self->t.gguf, format.close);
    } else {
        chat_rewind(c, 1);
    }
    return count;
}

static void qwen_close(struct llm * llm) {
    struct qwen * self = (struct qwen *)llm;
    for (int32_t l = 0; l < LAYERS; l++) {
        free(self->layers[l].keys);
        free(self->layers[l].values);
        free(self->layers[l].state);
        free(self->layers[l].conv);
    }
    talker_close(&self->t);
    free(self);
}

static void qwen_load(struct qwen * self) {
    struct gguf * g = &self->t.gguf;
    const bool packed = g->packed;
    uint32_t type = 0;
    uint64_t count = 0;
    g->digits = 1;
    g->faults += g->vocab_size == VOCAB ? 0 : 1;
    for (int32_t l = 0; l < LAYERS && g->faults == 0; l++) {
        layer_open(self, l);
    }
    self->embed = gguf_info(g, "token_embd.weight", &type, &count);
    g->faults += type == GGUF_Q8_0 && count == (uint64_t)VOCAB * DIM ? 0 : 1;
    self->output_norm = gguf_tensor(g, "output_norm.weight", 0);
    g->packed = true;
    self->output = gguf_matrix(g, "token_embd.weight", 0);
    g->packed = packed;
    rope_rates(self->rope_rate, ROT / 2, 10000000.0f);
}

static const struct llm methods = {
    .name = "qwen", .reset = qwen_reset, .message = qwen_message,
    .count = talker_count, .room = talker_room, .reply = qwen_reply,
    .rewind = talker_rewind, .close = qwen_close
};

static const struct chat hooks = {
    .forward = forward, .shift = state_shift, .save = state_save,
    .load = state_load
};

static struct llm * qwen_open(const char * path, struct backend * backend,
                              const char * const * options) {
    bool packed = false;
    int32_t context = 0;
    const bool valid = talker_options(options, "float", &packed, &context);
    const struct store store = {
        .state_size = (LAYERS - LAYERS / INTERVAL) * state_bytes() +
                      DIM * sizeof(float)
    };
    struct qwen * self = valid ?
                         talker_new(sizeof *self, &methods, &hooks) : NULL;
    const bool mapped = self != NULL &&
                        chat_open(&self->t.chat, context, &store) &&
                        gguf_open(&self->t.gguf, path, backend, packed);
    if (mapped) {
        qwen_load(self);
    }
    const bool ready = mapped && self->t.gguf.faults == 0;
    if (!ready && self != NULL) {
        qwen_close(&self->t.llm);
    }
    return ready ? &self->t.llm : NULL;
}

INSTALL(llm, qwen,
        .pack = "leok7v/Qwen3.5-0.8B-Astra-GGUF/"
                "Qwen3.5-0.8B-Astra-Q8_0.gguf",
        .keys = "weights context", .open = qwen_open)

#ifndef NO_MAIN

int main(int argc, char ** argv) {
    (void)argc;
    return llm_run("qwen", (const char * const *)argv + 1);
}

#endif
