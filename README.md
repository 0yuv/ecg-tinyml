# ecg-tinyml

A five-class ECG beat classifier small enough for a microcontroller, with a
hand-written C inference path that reproduces the trained model bit-for-bit.

A heart rhythm monitor normally means a phone or a server. A chip the size of a
fingernail can read the electrical signal and flag an abnormal beat on the spot, with
no network and no cloud. The obstacle is memory, and this model clears it: a 1D-CNN
compressed to **2,940 bytes**, **3.8x smaller** than float, for **0.30 accuracy
points**. The compressed inference is verified against the trained model on **200 of
200 test beats**.

2,940 bytes, 3.8x smaller than float, at a 0.30 accuracy-point cost, with C inference matching the trained model on 200 of 200 beats.

## Results

Inter-patient DS1/DS2 split (no patient in both sides), 51,008 train / 49,697 test
beats. Model: 2,789 parameters.

| | Accuracy | Macro F1 | Size |
|---|---|---|---|
| Float | 0.5854 | 0.270 | 11,156 B |
| **int8** | **0.5824** | **0.271** | **2,940 B** |

- Quantization cost: **-0.30 accuracy points** for a **3.8x smaller** model.
- Float/int8 prediction agreement: **97.95%**.
- **C vs NumPy parity: 200/200 predictions identical, max logit error 1e-5.**

Per class, the model finds ventricular beats well (recall 0.93) and normal beats
moderately (0.58). The rare F and Q classes have hundreds or single-digit samples and
are not learned, which is the central difficulty of AAMI classification.

## Why inter-patient

Random splits put the same patient's beats in train and test and inflate accuracy.
This uses the standard de Chazal DS1/DS2 record split; a test asserts the two sets
are disjoint.

## Companion detector

[qrs-silicon](https://github.com/0yuv/qrs-silicon) locates each heartbeat as
synthesizable RTL for the same microcontroller class, then this classifier labels the
detected beat. Both run live on real data in the
[ECG Space](https://huggingface.co/spaces/0yuv/ecg-pipeline).

## Reproduce

```
pip install -r requirements.txt
PYTHONPATH=src python -m ecgtiny.data    # audit + split
PYTHONPATH=src python -m ecgtiny.export_c
make parity                              # C vs NumPy check
make test                                # 5 data tests
```

## Layout

```
src/ecgtiny/data.py      MIT-BIH loader, AAMI mapping, DS1/DS2 split
src/ecgtiny/model.py     CNN, class-weighted training, int8 quantization
src/ecgtiny/export_c.py  emit C weights + model descriptor
c/infer.c                fixed-point inference
c/parity.c               C-vs-NumPy parity harness
```

## Related work

AAMI beat classification is a mature benchmark (de Chazal et al. 2004). Larger models
beat this one on accuracy. The contribution here is the full path from training to a
verified fixed-point C kernel with a measured quantization cost, and a model small
enough to fit a microcontroller.

## Scope

Research demonstration. On-device latency, RAM, and energy numbers come once the ESP32
board is in hand. int8 is simulated in NumPy, and the parity test is what guards the
gap to real fixed-point hardware.
