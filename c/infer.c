/*
 * Fixed-point int8 inference for the ECG beat classifier.
 *
 * Mirrors the NumPy golden path exactly:
 *   conv1d (int8 weights, float accumulate) -> ReLU -> maxpool (x2 for first two)
 *   -> adaptive-avg to 6 -> linear -> argmax
 *
 * Weights are dequantized to float at load time (they are tiny), so the numeric
 * path is float accumulation over int8-quantized weights — the same thing the
 * golden model does. This keeps the C simple and the parity exact. A fully
 * integer kernel is a later optimization; correctness first.
 *
 * The weight blob layout is documented in ecgtiny/export.c (writer).
 */
#include <math.h>
#include <stdint.h>
#include <string.h>

#include "infer.h"

static void conv1d(const float *x, int in_len, const conv_t *c, float *y,
                   int *out_len)
{
    int out = (in_len + 2 * c->pad - c->k) / c->stride + 1;
    for (int oc = 0; oc < c->out_c; oc++) {
        for (int t = 0; t < out; t++) {
            float acc = c->bias[oc];
            for (int ic = 0; ic < c->in_c; ic++) {
                const float *xi = x + (size_t)ic * in_len;
                const int8_t *wk = c->w + ((size_t)oc * c->in_c + ic) * c->k;
                for (int k = 0; k < c->k; k++) {
                    int pos = t * c->stride - c->pad + k;
                    if (pos < 0 || pos >= in_len) continue;
                    acc += xi[pos] * ((float)wk[k] * c->scale);
                }
            }
            y[(size_t)oc * out + t] = acc > 0.0f ? acc : 0.0f; /* ReLU */
        }
    }
    *out_len = out;
}

static void maxpool(const float *x, int c, int in_len, float *y, int *out_len)
{
    int out = in_len / 2;
    for (int ch = 0; ch < c; ch++) {
        const float *xi = x + (size_t)ch * in_len;
        for (int t = 0; t < out; t++) {
            float a = xi[2 * t], b = xi[2 * t + 1];
            y[(size_t)ch * out + t] = a > b ? a : b;
        }
    }
    *out_len = out;
}

static void adaptive_avg_6(const float *x, int c, int in_len, float *y)
{
    /* Split in_len into 6 near-equal bins, average each. */
    for (int ch = 0; ch < c; ch++) {
        const float *xi = x + (size_t)ch * in_len;
        for (int b = 0; b < 6; b++) {
            int lo = (int)((long)b * in_len / 6);
            int hi = (int)((long)(b + 1) * in_len / 6);
            if (hi <= lo) hi = lo + 1;
            float s = 0.0f;
            for (int t = lo; t < hi; t++) s += xi[t];
            y[(size_t)ch * 6 + b] = s / (float)(hi - lo);
        }
    }
}

void ecg_predict(const model_t *m, const float *beat, float logits[5])
{
    float buf_a[16 * 200], buf_b[16 * 200], pooled[16 * 200];
    const float *x = beat;
    int len = 200, ch = 1;

    /* conv -> relu -> (pool) chain */
    conv1d(x, len, &m->conv0, buf_a, &len);
    ch = m->conv0.out_c;
    maxpool(buf_a, ch, len, buf_b, &len);

    conv1d(buf_b, len, &m->conv1, buf_a, &len);
    ch = m->conv1.out_c;
    maxpool(buf_a, ch, len, buf_b, &len);

    conv1d(buf_b, len, &m->conv2, buf_a, &len);
    ch = m->conv2.out_c;
    len = len; /* no pool after conv2 */

    adaptive_avg_6(buf_a, ch, len, pooled);

    /* linear head: pooled has ch*6 features */
    for (int o = 0; o < 5; o++) {
        float acc = m->head_bias[o];
        const int8_t *wr = m->head_w + (size_t)o * (ch * 6);
        for (int i = 0; i < ch * 6; i++)
            acc += pooled[i] * ((float)wr[i] * m->head_scale);
        logits[o] = acc;
    }
}

int ecg_argmax(const float logits[5])
{
    int best = 0;
    for (int i = 1; i < 5; i++)
        if (logits[i] > logits[best]) best = i;
    return best;
}
