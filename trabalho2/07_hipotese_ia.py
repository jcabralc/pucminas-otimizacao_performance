"""Etapa 7: previsões da IA (docs/trabalho2-hipotese-ia.md) contra a medição."""
from comum import ler_json, salvar_json

g, q = ler_json("ganho.json"), ler_json("qualidade.json")
m = {k: v["p50"] for k, v in g["modelo"].items()}
fim = g["fim_a_fim"]["int8"]
disco = ler_json("compressao.json")["disco_mb"]
v8, va = q["variantes"]["int8"], q["variantes"]["aluno512"]

# (previsão, faixa, medido, unidade)
previsoes = [
    ("P1a ganho do int8 no modelo", (2.5, 4.0), m["fp32"] / m["int8"], "x"),
    ("P1b p50 do modelo int8", (1.1, 1.7), m["int8"], "ms"),
    ("P2 arquivo int8", (23.5, 24.5), disco["int8"], "MB"),
    ("P3a queda de F1 do int8", (-0.2, 0.3), v8["queda_pp"], "p.p."),
    ("P3b limite superior do IC do int8", (float("-inf"), 0.5), v8["ic_sup_pp"], "p.p."),
    ("P4 ONNX Runtime fp32 sobre PyTorch fp32", (0.9, 1.2), m["fp32"] / m["ort_fp32"], "x"),
    ("P5 ONNX Runtime int8 sobre PyTorch int8", (0.9, 1.4), m["int8"] / m["ort_int8"], "x"),
    ("P6 queda de F1 da destilação", (-0.3, 1.0), va["queda_pp"], "p.p."),
    ("P7a p50 fim a fim, int8 + pré rápido", (2.2, 2.9), fim["p50"], "ms"),
    ("P7b p95 fim a fim, int8 + pré rápido", (3.3, 4.6), fim["p95"], "ms"),
]
saida = []
for texto, (lo, hi), medido, un in previsoes:
    ok = lo <= medido <= hi
    faixa = f"até {hi}" if lo == float("-inf") else f"{lo} a {hi}"
    print(f"{texto:<44} {faixa:>12} {un:<5} medido {medido:7.2f}  "
          f"{'confirmada' if ok else 'refutada'}")
    saida.append({"previsao": texto, "faixa": faixa, "unidade": un, "medido": medido,
                  "veredito": "confirmada" if ok else "refutada"})
salvar_json("hipotese_ia.json", saida)
