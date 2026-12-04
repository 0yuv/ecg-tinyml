#ifndef INFER_H
#define INFER_H

#include <stdint.h>

typedef struct {
    const int8_t *w;
    float scale;
    const float *bias;
    int out_c, in_c, k, stride, pad, pool;
} conv_t;

typedef struct {
    conv_t conv0, conv1, conv2;
    const int8_t *head_w;
    float head_scale;
    const float *head_bias;
} model_t;

/* Run inference on one 200-sample beat; fills logits[5]. */
void ecg_predict(const model_t *m, const float *beat, float logits[5]);

/* Index of the largest logit. */
int ecg_argmax(const float logits[5]);

#endif
