"""Etapa 1: baseline do serviço como está hoje.

Mede responder_baseline com o mesmo chamado repetido (ruído da máquina) e
com chamados variados do conjunto de teste (inclui a variação que vem do
tamanho do texto). Também calcula F1, tamanho do modelo e custo.

    python 01_baseline.py --threads 4
"""
import os

import numpy as np

from comum import (CACHE_MODELO, argumentos, caminho, coleta, preparar,
                   salvar_json, tt)

args = argumentos("baseline")

# ambiente
print("== ficha de ambiente")
ficha = coleta.ficha_ambiente(extras={"threads_torch_configurado": args.threads})
b = preparar(args.threads)

# medições
print("\n== baseline (responder_baseline, um chamado por vez)")
am_rep = tt.medir(lambda: b.responder_baseline(b.exemplo),
                  n=args.n, aquecimento=args.aquecimento)
r_rep = tt.resumo("baseline · chamado repetido", am_rep)

am_var = tt.medir(b.responder_baseline, n=args.n, aquecimento=args.aquecimento,
                  entradas=b.textos_teste)
r_var = tt.resumo("baseline · chamados variados", am_var)

coleta.salvar_amostras(caminho("amostras_baseline.csv"),
                       {"baseline_repetido": am_rep, "baseline_variado": am_var})
print("[gravado] resultados/amostras_baseline.csv")

# guarda quais chamados entraram na medição (medir() pula os de aquecimento)
# para cruzar tamanho do texto com latência
idx = [(args.aquecimento + i) % len(b.textos_teste) for i in range(args.n)]
comprimentos = [len(b.textos_teste[k]) for k in idx]
with open(caminho("entradas_variado.csv"), "w", encoding="utf-8") as f:
    f.write("i,indice_teste,caracteres,latencia_ms\n")
    for i, (k, c, lat) in enumerate(zip(idx, comprimentos, am_var)):
        f.write(f"{i},{k},{c},{lat:.4f}\n")
corr = float(np.corrcoef(comprimentos, am_var)[0, 1])
print(f"\nchamados variados: {min(comprimentos)}..{max(comprimentos)} caracteres "
      f"(exemplo repetido: {len(b.exemplo)}); correlação comprimento x latência = {corr:+.2f}")

# qualidade
f1 = b.f1_fp32()
Xv, yv = b.verificacao()
f1_verif = tt.f1_macro(yv, tt.prever(b.modelo, Xv))
print(f"\nmacro-F1 do baseline: teste (800) = {f1:.4f} · verificação (4000) = {f1_verif:.4f}")

artefato_mb = os.path.getsize(CACHE_MODELO) / 1e6
print(f"artefato em disco (state_dict fp32): {artefato_mb:.1f} MB")

# contrato
saida = {"args": vars(args), "f1_teste": f1, "f1_verificacao": f1_verif,
         "artefato_mb": artefato_mb, "correlacao_comprimento_latencia": corr,
         "comprimento_exemplo": len(b.exemplo)}
for chave, r in (("repetido", r_rep), ("variado", r_var)):
    thr = 1000.0 / r["p50"]
    n_rep = tt.replicas_para(thr)
    custo = tt.custo_mensal(thr)
    print(f"\n--- contrato com o p95 do chamado {chave} "
          f"(throughput 1 réplica = 1000/p50 = {thr:.0f} req/s)")
    tt.avaliar_contrato(p95_ms=r["p95"], throughput=thr, artefato_mb=artefato_mb,
                        queda_f1_pp=0.0)
    saida[chave] = {**r, "aquecimento": args.aquecimento, "throughput_req_s": thr,
                    "replicas_pico": n_rep, "custo_mensal_usd": custo,
                    "custo_por_1k_usd": tt.custo_por_1k(thr)}

saida["ganho_necessario_p95"] = r_var["p95"] / tt.CONTRATO["p95_ms"]
saida["ganho_necessario_throughput"] = tt.CONTRATO["throughput_req_s"] / (1000 / r_var["p50"])
print(f"\nPara cumprir o contrato o serviço precisa ficar ~{saida['ganho_necessario_p95']:.1f}x "
      f"mais rápido no p95 e ~{saida['ganho_necessario_throughput']:.1f}x no throughput.")

salvar_json("ficha_ambiente.json", ficha)
salvar_json("baseline_resumo.json", saida)
