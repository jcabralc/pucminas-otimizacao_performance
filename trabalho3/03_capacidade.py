"""Etapa 3: vazão máxima de cada configuração, com 16 clientes em malha fechada."""
import csv
import os
import random

from comum import caminho, conferir_maquina, np, salvar_json, tt
from replica import CONFIGS, NOMES, Replica, capacidade

REPETICOES = 5
CPUS_GERADOR = {4, 5, 6, 7}
conferir_maquina()
os.sched_setaffinity(0, CPUS_GERADOR)
textos = tt.gerar_tickets(tt.N_VERIFICACAO, tt.SEED + 1)[0]

casos = [(c, "2,3") for c in CONFIGS]
# diagnóstico: os mesmos 2 processos em dois núcleos físicos (o gerador fica com 4 a 7)
casos.append(("2p1t", "0,2"))
linhas = []
for rep in range(REPETICOES):
    random.Random(rep).shuffle(casos)
    for config, cpus in casos:
        with Replica(config, cpus) as r:
            cap = capacidade(r, textos)
            meio = r.registros[len(r.registros) // 5:]
        linhas.append({"config": config, "cpus": cpus, "repeticao": rep, "req_s": cap,
                       "lote_medio": float(np.mean([k for k, _ in meio])),
                       "servico_p50_ms": float(np.median([s for _, s in meio]))})
        print(f"{rep}  {config:<10} CPUs {cpus}  {cap:7.0f} req/s  lote médio "
              f"{linhas[-1]['lote_medio']:.1f}", flush=True)

with open(caminho("capacidade.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, linhas[0].keys())
    w.writeheader()
    w.writerows(linhas)

resumo = {}
for config, cpus in casos:
    ls = [l for l in linhas if (l["config"], l["cpus"]) == (config, cpus)]
    v = [l["req_s"] for l in ls]
    chave = config if cpus == "2,3" else config + "_2nucleos"
    resumo[chave] = {"mediana": float(np.median(v)), "min": min(v), "max": max(v),
                     "cv": float(np.std(v) / np.mean(v) * 100),
                     "lote_medio": float(np.median([l["lote_medio"] for l in ls])),
                     "servico_p50_ms": float(np.median([l["servico_p50_ms"] for l in ls]))}
print()
for c, v in resumo.items():
    print(f"{c:<14} {v['mediana']:7.0f} req/s  ({v['min']:.0f} a {v['max']:.0f}, CV {v['cv']:.0f}%)")
salvar_json("capacidade.json", {"nomes": NOMES, "resumo": resumo, "repeticoes": REPETICOES})
