"""Carrega uma variante e mostra a memória do processo. Chamado pelo 04_memoria.py."""
import json
import os
import sys

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(AQUI), "tartaruga_e_apoio"))
import numpy as np  # noqa: E402

from coleta import memoria_processo_mb  # noqa: E402

arquivo, com_torch = sys.argv[1], sys.argv[2] == "torch"
x = np.load(os.path.join(AQUI, "artefatos", "x_exemplo.npy"))
if com_torch:
    import tartaruga as tt
    import torch
    torch.set_num_threads(2)
if arquivo.endswith(".onnx"):
    import onnxruntime as ort
    antes = memoria_processo_mb()["rss_mb"]
    o = ort.SessionOptions()
    o.intra_op_num_threads = 2
    o.inter_op_num_threads = 1
    o.add_session_config_entry("session.intra_op.allow_spinning", "0")
    s = ort.InferenceSession(arquivo, o, providers=["CPUExecutionProvider"])
    for _ in range(20):
        s.run(None, {"entrada": x})
else:
    antes = memoria_processo_mb()["rss_mb"]
    m = torch.load(arquivo, weights_only=False).eval()
    with torch.no_grad():
        for _ in range(20):
            m(torch.from_numpy(x))
m = memoria_processo_mb()
# o pico do getrusage vem herdado do processo pai; o VmHWM conta só este processo
with open("/proc/self/status", encoding="utf-8") as f:
    m["pico_mb"] = next(int(l.split()[1]) for l in f if l.startswith("VmHWM")) * 1024 / 1e6
print(json.dumps({"antes_mb": antes, **m}))
