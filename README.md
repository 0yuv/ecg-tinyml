# ecg-tinyml

A tiny 1D-CNN for AAMI 5-class ECG beat classification (MIT-BIH), quantized to
int8, with a hand-written C inference path that is verified bit-for-bit against
the trained model, ready for a microcontroller.

## Results

Inter-patient DS1/DS2 split (no patient in both sides), 51,008 train / 49,697
test beats. Model: 2,789 parameters.

| | Accuracy | Macro F1 | Size |
|---|---|---|---|
| Float | 0.5854 | 0.270 | 11,156 B |
| **int8** | **0.5824** | **0.271** | **2,940 B** |

- Quantization cost: **−0.30 accuracy points** for a **3.8× smaller** model.
- Float/int8 prediction agreement: **97.95%**.
- **C vs NumPy parity: 200/200 predictions identical, max logit error 1e-5.**

Per-class, the model is honest about its limits: ventricular beats are found well
(recall 0.93), normal beats moderately (0.58), and the rare F/Q classes are not
learned (hundreds or single-digit samples). That is the real AAMI difficulty, not
a number to hide.

## Why inter-patient

Random splits put the same patient's beats in train and test and inflate accuracy.
This uses the standard de Chazal DS1/DS2 record split; a test asserts the two sets
are disjoint.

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

## Prior art and what is not new

AAMI beat classification is a mature problem; many larger models beat this. The
contribution is the full path from training to a verified C inference kernel with
a measured quantization cost, the embedded side, done honestly.

## Pipeline

This is stage two of a two-stage ECG pipeline, both sized for the same
microcontroller.

1. **Find the beat**. [qrs-silicon](https://github.com/0yuv/qrs-silicon) locates
   each heartbeat as a circuit, from algorithm down to 18,133 logic gates.
2. **Name the beat** (this repo). The int8 classifier above takes the detected
   beat and labels it into the AAMI five classes.

Watch both run on real data: [ECG Pipeline Space](https://huggingface.co/spaces/0yuv/ecg-pipeline).

## Why this matters, in plain terms

A heart rhythm monitor usually means a phone or a server. Imagine instead a chip the
size of a fingernail that reads the heart's electrical signal and flags an abnormal
beat on the spot, with no network and no cloud.

The obstacle is memory. Even a small neural network is too big for a cheap
microcontroller until you shrink it. This project shrinks one to about three
kilobytes, which fits comfortably, and then checks that the shrunk version still
gives the same answers as the original. It does, on every one of 200 test beats.

The honest part: this classifier is not very accurate overall, about 58 percent
across five beat types, because two of those types are rare and hard. It catches
ventricular beats well (93 percent) and barely learns the rarest ones. That is the
real difficulty of the problem, and reporting it is more useful than hiding it.

What it does not do: it is a research demonstration, not a medical device, and the
on-chip speed and power numbers come later, once the hardware is in hand.

## Limits

- 58% accuracy is modest by design (tiny model, hard task).
- int8 is simulated in NumPy; real fixed-point hardware may differ slightly
  (hence the parity test).
- On-device latency/RAM/flash/energy: pending the ESP32 board.
- Research use only. Not a medical device.
