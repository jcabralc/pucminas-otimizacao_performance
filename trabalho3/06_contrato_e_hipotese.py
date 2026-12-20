"""Etapa 6: contrato no pico de 1.600 req/s e previsões da IA contra a medição."""
import math

from comum import DEMANDA, LAMBDA, UTILIZACAO_ALVO, ler_json, salvar_json, tt

cap = ler_json("capacidade.json")["resumo"]
carga = ler_json("carga.json")["resumo"]
q = ler_json("qualidade.json")
curva = ler_json("curva_lote.json")
art = ler_json("ponto_de_partida.json")["artefato_mb"]
pior = max(v["ic_sup_pp"] for v in q["contra_ref"].values())

contrato = {}
for c in ("t2", "1p2t", "2p1t", "microlote"):
    util = cap[c]["mediana"] * UTILIZACAO_ALVO  # quanto cada réplica recebe, com folga
    n, custo = tt.replicas_para(util, DEMANDA), tt.custo_mensal(util, DEMANDA)
    e = carga[f"{c}@{LAMBDA:.0f}"]
    print(f"\n== {c} (vazão já com a folga, p95 a {LAMBDA:.0f} req/s por réplica)")
    tudo = tt.avaliar_contrato(p95_ms=e["p95"], throughput=util, artefato_mb=art, queda_f1_pp=pior,
                               demanda=DEMANDA)
    contrato[c] = {"capacidade": cap[c]["mediana"], "com_folga": util, "replicas": n, "custo": custo,
                   "utilizacao_a_800": LAMBDA / cap[c]["mediana"], "p95_a_800": e["p95"],
                   "cumpre": bool(tudo), "latencia_ok": e["p95"] <= 4, "folga_ok": util >= LAMBDA}

aptas = [c for c, v in contrato.items() if v["cumpre"]]
escolhida = max(aptas, key=lambda c: contrato[c]["capacidade"], default=None)
print(f"\ncumprem tudo: {aptas} · maior capacidade: {escolhida}")

l4, l1 = (next(x for x in curva["linhas"] if x["lote"] == k)["p50"] for k in (4, 1))
m, dois = carga["microlote@800"], carga["2p1t@800"]
itens = [
    ("Capacidade, 1 processo e 2 threads (req/s)", 1050, 1350, cap["1p2t"]["mediana"]),
    ("Capacidade, 2 processos e 1 thread (req/s)", 1050, 1550, cap["2p1t"]["mediana"]),
    ("Razão entre as duas", 0.9, 1.25, cap["2p1t"]["mediana"] / cap["1p2t"]["mediana"]),
    ("p95 a 800 req/s com 2 processos (ms)", 2.8, 4.8, dois["p95"]),
    ("p99 a 800 req/s com 2 processos (ms)", 4, 8, dois["p99"]),
    ("Maior lote em 4 ms, esperando encher", 2, 3, curva["operacao"] or math.nan),
    ("Tempo do modelo com lote 4 / lote 1", 1.3, 2.2, l4 / l1),
    ("Capacidade com microlote (req/s)", 1600, 2500, cap["microlote"]["mediana"]),
    ("Microlote / 1 processo sem lote", 1.4, 2.0, cap["microlote"]["mediana"] / cap["1p2t"]["mediana"]),
    ("p95 a 800 req/s com microlote (ms)", 1.7, 3.0, m["p95"]),
    ("Lote médio do microlote a 800 req/s", 1, 2, m["lote_medio"]),
]
hip = []
print()
for nome, a, z, medido in itens:
    v = "na faixa" if a <= medido <= z else ("abaixo da faixa" if medido < a else "acima da faixa")
    hip.append({"item": nome, "min": a, "max": z, "medido": medido, "veredito": v})
    print(f"{nome:<46} {a:g} a {z:g}   medido {medido:.2f}   {v}")
salvar_json("contrato_hipotese.json", {"contrato": contrato, "escolhida": escolhida,
                                       "queda_pior_caso_pp": pior, "hipotese": hip})
