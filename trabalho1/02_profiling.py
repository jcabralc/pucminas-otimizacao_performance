"""Etapa 2: profiling. Fração do tempo de cada componente e teto de Amdahl.

A) cronômetro entre as etapas de uma cópia de responder_baseline; as
   frações do relatório saem daqui
B) cProfile, para ver quais funções gastam o tempo
C) torch.profiler, para ver quais operadores dentro do modelo

    python 02_profiling.py --threads 4
"""
import cProfile
import io
import pstats
import time

import numpy as np
import torch

from comum import (amdahl, argumentos, caminho, coleta, comparar, p50,
                   preparar, salvar_json, tt)

args = argumentos("profiling")
b = preparar(args.threads)
relogio = time.perf_counter

# ---------------------------------------------------------------- A
print("\n== A. cronômetro dentro do serviço (chamados variados)")


def responder_cronometrado(texto):
    # mesmas etapas de Bancada.responder_baseline, com tempo entre elas
    t0 = relogio()
    vet = tt.preprocess_lento(texto)
    t1 = relogio()
    x = torch.tensor([vet], dtype=torch.float32)
    t2 = relogio()
    b.modelo.train()
    logits = b.modelo(x)
    t3 = relogio()
    int(logits.argmax(1).item())
    t4 = relogio()
    return [(t1 - t0) * 1e3, (t2 - t1) * 1e3, (t3 - t2) * 1e3, (t4 - t3) * 1e3,
            (t4 - t0) * 1e3]


NOMES = ["pré-processamento (preprocess_lento)", "conversão lista -> tensor",
         "modelo (modo treino, com grafo)", "pós-processamento (argmax/item)",
         "fim a fim (soma das etapas)"]
textos = b.textos_teste
# Controle: o serviço original, sem cronômetro, nos mesmos chamados, para ver
# se medir as etapas mudou o tempo. Os dois são intercalados por rodada; na
# primeira tentativa medi um depois do outro e a máquina derivou 18% no meio.
RODADAS = 5
por_rodada = max(1, args.n // RODADAS)
aq = max(1, args.aquecimento // 2)
linhas_cron, controle = [], []
for r in range(RODADAS):
    base = r * (por_rodada + aq)
    lote = [textos[(base + i) % len(textos)] for i in range(por_rodada + aq)]
    for i, t in enumerate(lote):
        medida = responder_cronometrado(t)
        if i >= aq:
            linhas_cron.append(medida)
    controle += tt.medir(b.responder_baseline, n=por_rodada, aquecimento=aq, entradas=lote)
matriz = np.array(linhas_cron)                     # [n, 5]
acc = {nome: matriz[:, j].tolist() for j, nome in enumerate(NOMES)}
res = {nome: tt.resumo(nome, acc[nome], largura=40) for nome in NOMES}
acc["responder_baseline (sem instrumentação)"] = controle
res["controle"] = tt.resumo("responder_baseline (controle)", controle, largura=40)
coleta.salvar_amostras(caminho("amostras_componentes.csv"), acc)
print("[gravado] resultados/amostras_componentes.csv")

# fração = soma do tempo da etapa / soma do tempo total, nas n chamadas
# (com a mediana as partes não somariam 100%)
total_ms = matriz[:, 4].sum()
print(f"\n{'Componente':<40} {'p50 (ms)':>9} {'média (ms)':>11} {'Fração p':>9} {'Teto 1/(1-p)':>13}")
print("-" * 86)
tabela = []
for j, nome in enumerate(NOMES[:4]):
    p = matriz[:, j].sum() / total_ms
    teto = amdahl(p) if p < 1 else float("inf")
    tabela.append({"componente": nome, "p50_ms": res[nome]["p50"], "media_ms": float(matriz[:, j].mean()),
                   "p95_ms": res[nome]["p95"], "fracao": float(p), "teto_amdahl": teto})
    print(f"{nome:<40} {res[nome]['p50']:>9.2f} {matriz[:, j].mean():>11.2f} {p:>9.1%} {teto:>12.2f}x")
print(f"{'TOTAL (fim a fim)':<40} {res[NOMES[4]]['p50']:>9.2f} {matriz[:, 4].mean():>11.2f} {1:>9.0%}")
desvio = res["controle"]["p50"] / res[NOMES[4]]["p50"] - 1
print(f"\ncontrole sem instrumentação: p50 {res['controle']['p50']:.2f} ms "
      f"({desvio:+.1%} frente à soma das etapas)")

ganho_p95 = res["controle"]["p95"] / tt.CONTRATO["p95_ms"]
print(f"\nGanho necessário para o p95 caber em {tt.CONTRATO['p95_ms']} ms: ~{ganho_p95:.1f}x.")
for linha in tabela:
    if linha["teto_amdahl"] < ganho_p95:
        print(f"  - otimizar só '{linha['componente']}' não basta: "
              f"teto {linha['teto_amdahl']:.2f}x")
p_dois = tabela[0]["fracao"] + tabela[2]["fracao"]
print(f"  - pré-processamento + modelo juntos: {p_dois:.0%} do tempo, teto {amdahl(p_dois):.1f}x")

xs = [torch.tensor([tt.preprocess_lento(t)], dtype=torch.float32) for t in textos[:20]]
partes = {l["componente"]: l["p50_ms"] for l in tabela}
n_total = args.n

# ---------------------------------------------------------------- B
print("\n== B. cProfile em responder_baseline (50 chamados)")
perfil = cProfile.Profile()
perfil.enable()
for t in textos[:50]:
    b.responder_baseline(t)
perfil.disable()
perfil.dump_stats(caminho("cprofile_baseline.prof"))

fluxo = io.StringIO()
est = pstats.Stats(perfil, stream=fluxo)
est.sort_stats("tottime").print_stats(15)
fluxo.write("\n\n===== ordenado por cumtime =====\n")
est.sort_stats("cumtime").print_stats(15)
texto = fluxo.getvalue()
with open(caminho("cprofile_baseline.txt"), "w", encoding="utf-8") as f:
    f.write(texto)
print(texto[texto.index("ncalls"):][:2500])

# agrupa o tottime por tipo de função
grupos = {"md5 (openssl_md5 + hexdigest)": 0.0, "str.encode": 0.0,
          "corpo de preprocess_lento (laço, int(hex,16), regex...)": 0.0,
          "torch (forward, tensor, autograd)": 0.0, "outros": 0.0}
for (arquivo, _linha, func), (_cc, _nc, tottime, _ct, _callers) in est.stats.items():
    if "md5" in func or "hexdigest" in func:
        g = "md5 (openssl_md5 + hexdigest)"
    elif "'encode' of 'str'" in func:
        g = "str.encode"
    elif func == "preprocess_lento":
        g = "corpo de preprocess_lento (laço, int(hex,16), regex...)"
    elif "torch" in arquivo or "torch" in func:
        g = "torch (forward, tensor, autograd)"
    else:
        g = "outros"
    grupos[g] += tottime
total_prof = sum(grupos.values())
print(f"\n{'família (tottime agregado)':<58} {'s':>7} {'fração':>8}")
for g, s in grupos.items():
    print(f"{g:<58} {s:>7.3f} {s / total_prof:>8.1%}")


# quanto o cProfile deixa o serviço mais lento
def sob_cprofile():
    pr = cProfile.Profile()
    pr.enable()
    b.responder_baseline(b.exemplo)
    pr.disable()


acc_ovh = comparar([("sem profiler", lambda: b.responder_baseline(b.exemplo)),
                    ("sob cProfile", sob_cprofile)], rodadas=3, n=10, aquecimento=2)
sobrecusto = p50(acc_ovh["sob cProfile"]) / p50(acc_ovh["sem profiler"])
print(f"\nsobrecusto do cProfile no serviço: {sobrecusto:.1f}x")

# ---------------------------------------------------------------- C
print("\n== C. torch.profiler, modelo em modo treino (como no baseline)")
from torch.profiler import ProfilerActivity, profile  # noqa: E402

b.modelo.train()
for _ in range(5):
    b.modelo(xs[0])
with profile(activities=[ProfilerActivity.CPU], profile_memory=True) as prof:
    for k in range(20):
        b.modelo(xs[k % len(xs)])
tabela_torch = prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=10)
with open(caminho("torch_profiler_modelo.txt"), "w", encoding="utf-8") as f:
    f.write(tabela_torch)
print("\n".join(l[:120] for l in tabela_torch.splitlines()))

# limitado por conta ou por memória? (aula 2, 4.1)
n_par = sum(p.numel() for p in b.modelo.parameters())
bytes_pesos = sum(p.numel() * p.element_size() for p in b.modelo.parameters())
t_mod = partes["modelo (modo treino, com grafo)"] / 1000
print(f"\nmodelo: {n_par / 1e6:.1f} M parâmetros, {bytes_pesos / 1e6:.0f} MB lidos por chamada -> "
      f"{bytes_pesos / 1e9 / t_mod:.1f} GB/s, {2 * n_par / 1e9 / t_mod:.1f} GFLOP/s "
      f"(~{2 * n_par / bytes_pesos:.1f} FLOP/byte)")

salvar_json("componentes_amdahl.json", {
    "args": vars(args), "n_por_componente": n_total, "tabela": tabela,
    "resumos": res, "ganho_necessario_p95": ganho_p95,
    "cprofile_familias_s": grupos, "cprofile_sobrecusto_x": sobrecusto,
    "modelo_gb_s": bytes_pesos / 1e9 / t_mod, "modelo_gflop_s": 2 * n_par / 1e9 / t_mod,
    "medido_em": time.strftime("%Y-%m-%d %H:%M:%S"),
})
