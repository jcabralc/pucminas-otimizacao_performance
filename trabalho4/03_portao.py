"""Etapa 3: mede o ruído do portão, define a tolerância e testa se ele barra pioras."""
import json
import os

import portao
from comum import DIR_T2, MODELO_FINAL, MODELO_FP32, conferir_maquina, np, salvar_json, tt

EXECUCOES = 20
conferir_maquina()
ALUNO = os.path.join(DIR_T2, "aluno512.pt")
quedas = {a: portao.queda_de_f1(a) for a in (MODELO_FINAL, ALUNO, MODELO_FP32)}
fixos = {"artefato_mb": os.path.getsize(MODELO_FINAL) / 1e6, "queda_f1_pp": quedas[MODELO_FINAL]}
os.sched_setaffinity(0, {4, 5, 6, 7})

execs = []
for i in range(EXECUCOES):
    execs.append({**portao.medir("final", 100 + i), **fixos})
    print(f"{i + 1:>2}  p95 {execs[-1]['p95_ms']:.2f} ms  {execs[-1]['throughput_req_s']:.0f} req/s", flush=True)
cv = {k: float(np.std([e[k] for e in execs]) / np.mean([e[k] for e in execs]) * 100)
      for k in ("p95_ms", "throughput_req_s")}
tolerancia = max(10.0, 2.5 * max(cv.values()))
print(f"CV do p95 {cv['p95_ms']:.1f}%, da capacidade {cv['throughput_req_s']:.1f}% -> tolerância {tolerancia:.0f}%")

# alarme falso: execuções 11 a 20 contra a mediana das 10 anteriores
falsos = {}
for tol in (5.0, 10.0, tolerancia):
    falsos[f"{tol:.1f}"] = sum(
        not tt.portao_performance(execs[i], portao.referencia(execs[:i]), tol, portao.CONTRATO, imprimir=False)[0]
        for i in range(10, EXECUCOES))
print(f"alarmes falsos em {EXECUCOES - 10} execuções, sem medir de novo:", falsos)

historico = execs[-portao.JANELA:]
with open(portao.HISTORICO, "w", encoding="utf-8") as f:
    json.dump({"tolerancia_pct": tolerancia, "medicoes": historico}, f, indent=1)

testes = {}
for config, arquivo in (("final", MODELO_FINAL), ("sem_microlote", MODELO_FINAL), ("pre_python", MODELO_FINAL),
                        ("sem_cache", MODELO_FINAL), ("aluno512", ALUNO), ("fp32", MODELO_FP32)):
    ok, tentativas = portao.avaliar(config, arquivo, historico, tolerancia, quedas[arquivo], semente=500)
    testes[config] = {"aprovado": ok, "tentativas": tentativas}
    print(f"\n{config}: {'APROVADO' if ok else 'REPROVADO'} em {len(tentativas)} medição(ões)")
    for t in tentativas:
        print("  ", {k: round(v, 2) for k, v in t["medido"].items()})
        for x in t["falhas"]:
            print("    -", x)
salvar_json("portao.json", {"execucoes": execs, "cv": cv, "tolerancia_pct": tolerancia, "alarmes_falsos": falsos,
                            "referencia": portao.referencia(historico), "testes": testes,
                            "contrato": portao.CONTRATO})
