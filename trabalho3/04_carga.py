"""Etapa 4: latência sob carga, em malha aberta com chegadas de Poisson."""
import csv
import os
import random

from comum import CPUS_SERVICO, caminho, conferir_maquina, estatisticas, np, salvar_json, tt
from replica import CONFIGS, Replica

TAXAS = (400, 800, 1200, 1600)
REPETICOES, DURACAO, AQUECIMENTO, TRABALHADORES = 3, 5.0, 1.0, 32
conferir_maquina()
textos = tt.gerar_tickets(tt.N_VERIFICACAO, tt.SEED + 1)[0]
brutos = []      # config, taxa, repetição, latências, lotes
execucoes = []


def rodar(nome, fn, replicas, taxa, rep):
    for r in replicas:
        r.registros.clear()
    g = tt.carga_aberta(fn, taxa, DURACAO, trabalhadores=TRABALHADORES, entradas=textos,
                        aquecimento_s=AQUECIMENTO, poisson=True, seed=1000 * rep + taxa, imprimir=False)
    lotes = [k for r in replicas for k, _ in r.registros]
    e = estatisticas(g["latencias_ms"])
    e.update(config=nome, taxa=taxa, repeticao=rep, vazao=g["vazao_req_s"],
             atraso_gerador_p99=g["atraso_gerador_p99_ms"], lote_medio=float(np.mean(lotes)),
             # chamados que foram atendidos em um lote com mais de um
             em_lote=float(np.mean([k > 1 for k in lotes])),
             servico_medio=float(np.mean([s for r in replicas for _, s in r.registros])))
    execucoes.append(e)
    brutos.append((nome, taxa, rep, g["latencias_ms"]))
    print(f"{rep} {nome:<11}{taxa:>5}  p50 {e['p50']:8.2f}  p95 {e['p95']:8.2f}  p99 {e['p99']:8.2f}"
          f"  {e['vazao']:5.0f} req/s  gerador p99 {e['atraso_gerador_p99']:.2f}", flush=True)


os.sched_setaffinity(0, {4, 5, 6, 7})
for rep in range(REPETICOES):
    ordem = list(CONFIGS)
    random.Random(rep).shuffle(ordem)
    for config in ordem:
        with Replica(config, CPUS_SERVICO) as r:
            for taxa in TAXAS:
                rodar(config, r.pedir, [r], taxa, rep)

# as 2 réplicas ao mesmo tempo, cada uma em um núcleo, com o pico inteiro
os.sched_setaffinity(0, {0, 1, 6, 7})
for rep in range(REPETICOES):
    with Replica("microlote", "2,3") as a, Replica("microlote", "4,5") as c:
        sorteio = random.Random(rep)

        def balanceador(texto):
            return (a if sorteio.random() < 0.5 else c).pedir(texto)
        rodar("2_replicas", balanceador, [a, c], 1600, rep)

with open(caminho("amostras_carga.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["config", "taxa_req_s", "repeticao", "latencia_ms"])
    for nome, taxa, rep, lat in brutos:
        w.writerows((nome, taxa, rep, f"{x:.4f}") for x in lat)

resumo = {}
print("\njuntando as repetições")
for nome, taxa in dict.fromkeys((x[0], x[1]) for x in brutos):
    e = estatisticas(np.concatenate([x[3] for x in brutos if x[:2] == (nome, taxa)]))
    ex = [x for x in execucoes if (x["config"], x["taxa"]) == (nome, taxa)]
    e["p95_min"], e["p95_max"] = min(x["p95"] for x in ex), max(x["p95"] for x in ex)
    for c in ("vazao", "atraso_gerador_p99", "lote_medio", "em_lote", "servico_medio"):
        e[c] = float(np.mean([x[c] for x in ex]))
    e["em_andamento"] = e["vazao"] * e["media"] / 1000  # Little: L = λ W
    resumo[f"{nome}@{taxa}"] = e
    print(f"{nome:<11}{taxa:>5}  n={e['n']}  p50 {e['p50']:8.2f}  p95 {e['p95']:8.2f} "
          f"({e['p95_min']:.2f} a {e['p95_max']:.2f})  p99 {e['p99']:8.2f}  CV {e['cv']:.0f}%"
          f"  {e['vazao']:.0f} req/s  lote médio {e['lote_medio']:.2f}")
salvar_json("carga.json", {"resumo": resumo, "execucoes": execucoes, "duracao_s": DURACAO,
                           "aquecimento_s": AQUECIMENTO, "trabalhadores": TRABALHADORES})
