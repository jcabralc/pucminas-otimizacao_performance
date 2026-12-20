"""Etapa 2: curva de lote do modelo, joelho e ponto de operação."""
from comum import (LAMBDA, caminho, carregar_modelo, coleta, conferir_maquina, estatisticas, ler_json,
                   preparar, salvar_json, torch, tt)

LOTES = (1, 2, 3, 4, 6, 8, 16, 32, 64, 128, 256)
RODADAS, N = 5, 100
JOELHO = 0.25  # dobrar o lote rende menos que isso em vazão

conferir_maquina()
b = preparar()
torch.set_num_threads(2)
modelo = carregar_modelo()
X = b.X_teste


def fn(x):
    with torch.no_grad():
        return modelo(x).argmax(1)


amostras = {k: [] for k in LOTES}
for r in range(RODADAS):
    for k in LOTES:
        lotes = [X[i:i + k] for i in range(r * 10, r * 10 + 400, 4)]
        amostras[k] += tt.medir(fn, n=N, aquecimento=10, entradas=lotes)
coleta.salvar_amostras(caminho("amostras_lote.csv"), {f"lote_{k}": a for k, a in amostras.items()})

pre = ler_json("ponto_de_partida.json")["partes"]["pre_compilado"]["p95"]
linhas = []
print(f"{'lote':>5}{'p50':>9}{'p95':>9}{'ms/item':>9}{'req/s':>9}{'espera':>9}{'p95 fim':>9}")
for k in LOTES:
    e = estatisticas(amostras[k])
    espera = (k - 1) / LAMBDA * 1000
    # o pré-processamento roda na chegada; só o do último chamado soma
    fim = espera + pre + e["p95"]
    linhas.append({"lote": k, **e, "ms_item": e["p50"] / k, "req_s": 1000 * k / e["p50"],
                   "espera_ms": espera, "p95_fim_ms": fim, "cabe": fim <= tt.CONTRATO["p95_ms"]})
    l = linhas[-1]
    print(f"{k:>5}{l['p50']:>9.2f}{l['p95']:>9.2f}{l['ms_item']:>9.3f}{l['req_s']:>9.0f}"
          f"{espera:>9.2f}{fim:>9.2f}  {'cabe' if l['cabe'] else 'não cabe'}")

req = {l["lote"]: l["req_s"] for l in linhas}
ganhos = {k: req[2 * k] / req[k] - 1 for k in (1, 2, 4, 8, 16, 32, 64, 128)}
joelho = next((k for k, g in ganhos.items() if g < JOELHO), None)
operacao = max((l["lote"] for l in linhas if l["cabe"]), default=None)
print("ganho de vazão ao dobrar:", {k: f"{g:+.0%}" for k, g in ganhos.items()})
print(f"joelho: lote {joelho} · ponto de operação esperando encher: lote {operacao}")
salvar_json("curva_lote.json", {"linhas": linhas, "ganhos": ganhos, "joelho": joelho,
                                "operacao": operacao, "pre_p95": pre, "lambda": LAMBDA})
