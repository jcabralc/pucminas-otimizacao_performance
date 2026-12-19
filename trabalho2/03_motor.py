"""Etapa 3: exporta para ONNX, quantiza no ONNX Runtime e confere com o PyTorch."""
import onnx
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic

from comum import (DIR_ARTEFATOS, THREADS, artefato, logits_ort, mb, np, os, preparar,
                   salvar_json, tt)

ATOL = 1e-4  # tolerância declarada em docs/trabalho2-orcamento.md

b = preparar()
Xv, yv = b.verificacao()
b.exportar_onnx(artefato("ort_fp32"))
onnx.checker.check_model(onnx.load(artefato("ort_fp32")))
quantize_dynamic(artefato("ort_fp32"), artefato("ort_int8"), weight_type=QuantType.QInt8,
                 per_channel=True)

ref = np.load(os.path.join(DIR_ARTEFATOS, "logits_torch.npz"))
pred_ref = ref["fp32"].argmax(1)
saida = {"atol": ATOL, "rtol": 0.0, "n": len(yv), "onnx": onnx.__version__,
         "onnxruntime": ort.__version__, "opset": 17, "threads": THREADS, "variantes": {}}
logits = {}
for chave in ("ort_fp32", "ort_int8"):
    sessao = tt.sessao_onnx(artefato(chave), threads=THREADS)
    logits[chave] = logits_ort(sessao, Xv, 1)
for chave, z in {**logits, "int8": ref["int8"]}.items():
    dif = np.abs(z - ref["fp32"])
    r = {"allclose": bool(np.allclose(z, ref["fp32"], atol=ATOL, rtol=0)),
         "dif_max": float(dif.max()), "dif_media": float(dif.mean()),
         "alteradas": int((z.argmax(1) != pred_ref).sum()), "disco_mb": mb(artefato(chave))}
    saida["variantes"][chave] = r
    print(f"{chave:<10} allclose={r['allclose']}  dif. máx={r['dif_max']:.2e}  "
          f"alteradas={r['alteradas']} de {len(yv)}  {r['disco_mb']:.1f} MB")
saida["ort_int8_x_torch_int8_alteradas"] = int(
    (logits["ort_int8"].argmax(1) != ref["int8"].argmax(1)).sum())
print("ORT int8 x PyTorch int8, decisões diferentes:", saida["ort_int8_x_torch_int8_alteradas"])
saida["nos_int8"] = sorted({n.op_type for n in onnx.load(artefato("ort_int8")).graph.node})

np.savez(os.path.join(DIR_ARTEFATOS, "logits_ort.npz"), **logits)
salvar_json("equivalencia.json", saida)
