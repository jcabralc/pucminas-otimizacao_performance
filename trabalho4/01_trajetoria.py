"""Etapa 1: do baseline ao final, todas as configurações no mesmo protocolo."""
import csv
import os
import random
import time

from comum import (DEMANDA, MODELO_FINAL, MODELO_FP32, UTILIZACAO_ALVO, caminho, coleta, conferir_maquina,
                   estatisticas, np, preparar, salvar_json, tt)
from pre_final import preprocess_final
from replica import Replica, capacidade

CONFIGS = ["baseline", "pre_rapido", "m2", "m3", "final"]
RODADAS, N, SEGUNDOS = 10, 100, 2.0
conferir_maquina()
b = preparar()
textos = tt.gerar_tickets(tt.N_VERIFICACAO, tt.SEED + 1)[0]

# o pré-processamento final tem de dar a mesma saída, com e sem acento
ACENTOS = str.maketrans("aeioucAEIOU", "áéíõúçÁÊÍÓÜ")
acentuados = [t.translate(ACENTOS) for t in textos[:1000]]
estranhos = ["", "é", "ação não é", "İstanbul K 10 µs", "naïve “aspas” … 😀 fim"]
for nome, grupo in (("sem acento", b.textos + textos), ("com acento", acentuados + estranhos)):
    if not all(np.array_equal(preprocess_final(t), tt.preprocess_rapido(t)) for t in grupo):
        raise SystemExit(f"a saída mudou em textos {nome}")
    print(f"pré-processamento idêntico ao da bancada em {len(grupo)} textos {nome}")

ficha = coleta.ficha_ambiente(mostrar=False)
ficha["energia"] = "na tomada"  # conferido em conferir_maquina()
print(ficha)
os.sched_setaffinity(0, {4, 5, 6, 7})
replicas = {c: Replica(c) for c in CONFIGS}
lat = {c: [] for c in CONFIGS}  # uma lista por rodada
cap = {c: [] for c in CONFIGS}
for r in range(RODADAS):
    ordem = CONFIGS[:]
    random.Random(r).shuffle(ordem)
    bloco = textos[r * 110:r * 110 + 110]  # os mesmos chamados para todas na rodada
    for c in ordem:
        lat[c].append(tt.medir(replicas[c].pedir, n=N, aquecimento=10, entradas=bloco))
        time.sleep(0.5)
    for c in ordem:
        cap[c].append(capacidade(replicas[c], textos, segundos=SEGUNDOS))
        time.sleep(1.0)
    print(f"rodada {r + 1}:", "  ".join(f"{c} {cap[c][-1]:.0f}" for c in CONFIGS), flush=True)
memoria = {c: replicas[c].memoria_mb() for c in CONFIGS}
for rep in replicas.values():
    rep.fechar()


def ic_razao(a, z, resumo, n=2000):
    """resumo(a) / resumo(z), com IC de 95% sorteando rodadas inteiras."""
    a, z = np.asarray(a), np.asarray(z)
    rng, v = np.random.default_rng(tt.SEED), []
    for _ in range(n):
        i = rng.integers(0, len(a), len(a))  # pareado: na mesma rodada, os chamados são os mesmos
        v.append(resumo(a[i]) / resumo(z[i]))
    return {"razao": float(resumo(a) / resumo(z)), "ic95": [float(x) for x in np.percentile(v, [2.5, 97.5])]}


def p95(x):
    return np.percentile(x, 95)


resumo = {}
for c in CONFIGS:
    k = float(np.median(cap[c]))
    util = k * UTILIZACAO_ALVO
    arquivo = MODELO_FP32 if c in ("baseline", "pre_rapido") else MODELO_FINAL
    resumo[c] = {**estatisticas(np.concatenate(lat[c])), "capacidade": k, "capacidade_min": min(cap[c]),
                 "capacidade_max": max(cap[c]), "capacidade_cv": float(np.std(cap[c]) / np.mean(cap[c]) * 100),
                 "artefato_mb": os.path.getsize(arquivo) / 1e6, "replicas": tt.replicas_para(util, DEMANDA),
                 "custo": tt.custo_mensal(util, DEMANDA), "memoria_mb": memoria[c],
                 "ganho_p95": ic_razao(lat["baseline"], lat[c], p95),
                 "ganho_capacidade": ic_razao(cap[c], cap["baseline"], np.median)}
    e = resumo[c]
    print(f"{c:<11} p50 {e['p50']:6.2f}  p95 {e['p95']:6.2f}  CV {e['cv']:3.0f}%  {k:6.0f} req/s  "
          f"{e['artefato_mb']:5.1f} MB  {e['replicas']} réplicas  US$ {e['custo']:.0f}  "
          f"memória {memoria[c]:.0f} MB  ganho p95 {e['ganho_p95']['razao']:.1f}x "
          f"{np.round(e['ganho_p95']['ic95'], 1)}  capacidade {e['ganho_capacidade']['razao']:.1f}x "
          f"{np.round(e['ganho_capacidade']['ic95'], 1)}")

with open(caminho("medicoes.csv"), "w", newline="", encoding="utf-8") as f:  # formato da aula 6
    w = csv.writer(f)
    w.writerow(["config", "rodada", "ms"])
    w.writerows((c, r, f"{v:.4f}") for c in CONFIGS for r, l in enumerate(lat[c]) for v in l)
with open(caminho("capacidade.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["config", "rodada", "req_s"])
    w.writerows((c, r, v) for c in CONFIGS for r, v in enumerate(cap[c]))
salvar_json("trajetoria.json", resumo)
salvar_json("ficha_ambiente.json", ficha)
