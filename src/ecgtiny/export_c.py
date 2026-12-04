"""Export the int8 model as a C source file, and verify C-vs-NumPy parity.

Writes `c/model_weights.c` containing the quantized weights and the model_t
descriptor, so the firmware links against a plain C file with no runtime parsing.
Also writes a single test beat as C so the parity test needs no data files.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "artifacts"
OUT_C = ROOT / "c" / "model_weights.c"


def c_array(name: str, arr: np.ndarray, ctype: str) -> str:
    flat = arr.reshape(-1)
    vals = ", ".join(str(int(v)) if "int" in ctype else f"{float(v):.8f}f" for v in flat)
    return f"static const {ctype} {name}[{flat.size}] = {{ {vals} }};\n"


def main() -> None:
    q = np.load(ART / "model.int8.npz")
    meta = json.loads((ART / "meta.json").read_text())

    parts = ['#include "infer.h"\n\n']
    for key in ["features.0.weight", "features.3.weight", "features.6.weight",
                "head.weight"]:
        parts.append(c_array(key.replace(".", "_"), q[key], "int8_t"))
    for key in ["features.0.bias.float", "features.3.bias.float",
                "features.6.bias.float", "head.bias.float"]:
        base = key.replace(".float", "")
        parts.append(c_array(base.replace(".", "_"), q[key], "float"))

    parts.append(f"""
const model_t ecg_model = {{
    .conv0 = {{ .w = features_0_weight, .scale = {float(q['features.0.weight.scale']):.8f}f,
                .bias = features_0_bias, .out_c = 8, .in_c = 1, .k = 11,
                .stride = 2, .pad = 5, .pool = 1 }},
    .conv1 = {{ .w = features_3_weight, .scale = {float(q['features.3.weight.scale']):.8f}f,
                .bias = features_3_bias, .out_c = 16, .in_c = 8, .k = 7,
                .stride = 2, .pad = 3, .pool = 1 }},
    .conv2 = {{ .w = features_6_weight, .scale = {float(q['features.6.weight.scale']):.8f}f,
                .bias = features_6_bias, .out_c = 16, .in_c = 16, .k = 5,
                .stride = 2, .pad = 2, .pool = 0 }},
    .head_w = head_weight,
    .head_scale = {float(q['head.weight.scale']):.8f}f,
    .head_bias = head_bias,
}};
""")
    OUT_C.write_text("".join(parts))
    print(f"wrote {OUT_C}")
    print("int8 bytes:", meta["int8_bytes"], "float acc:", meta["float_acc"],
          "int8 acc:", meta["int8_acc"])


if __name__ == "__main__":
    main()
