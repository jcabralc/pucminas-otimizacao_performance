"""Etapa 4: hipóteses da IA (docs/trabalho1-hipotese-ia.md) contra a medição.

Rodar depois do 02 e do 03, porque usa os JSON deles.

    python 04_hipotese_ia.py --threads 4
"""
import json
import timeit

from comum import argumentos, caminho, coleta, preparar, salvar_json, tt

args = argumentos("hipótese da IA")
b = preparar(args.threads)

# H4: "meça com timeit e tire a média"
servico = lambda: b.responder_baseline(b.exemplo)  # noqa: E731
for _ in range(args.aquecimento):
    servico()
# intercalado em 5 rodadas: timeit (só dá a soma) e medir (dá cada amostra)
tempos_timeit, amostras = [], []
for _ in range(5):
    tempos_timeit.append(timeit.timeit(servico, number=args.n // 5))
    amostras += tt.medir(servico, n=args.n // 5, aquecimento=2)
media_timeit = sum(tempos_timeit) / (5 * (args.n // 5)) * 1000
r = tt.resumo("medir(), mesmo chamado", amostras)
media_amostras = sum(amostras) / len(amostras)
print(f"timeit (média de {5 * (args.n // 5)}): {media_timeit:.2f} ms | média das amostras do medir "
      f"{media_amostras:.2f} | p50 {r['p50']:.2f} | p95 {r['p95']:.2f}")
print("O contrato é em p95: a média não responde à pergunta do contrato.")


def ler(nome):
    try:
        with open(caminho(nome), encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        raise SystemExit(f"falta resultados/{nome}: rode antes 02_profiling.py e 03_verificacao.py")


comp = ler("componentes_amdahl.json")
verif = ler("verificacao.json")
fr = {l["componente"]: l["fracao"] for l in comp["tabela"]}
f_pre = fr["pré-processamento (preprocess_lento)"]
f_mod = fr["modelo (modo treino, com grafo)"]
f_conv = fr["conversão lista -> tensor"]
linhas_pre = verif.get("amostragem", {}).get("linhas_pre", {})
f_md5 = sum(v for k, v in linhas_pre.items() if "191" in k or "md5" in k)
f_pre_amostrado = verif.get("amostragem", {}).get("fracoes", {}).get("pré-processamento") or 1

# (afirmação, intervalo previsto, medido, condição extra)
PREVISOES = [
    ("H1 pré-processamento é o maior componente, entre 40% e 60% do fim a fim",
     (0.40, 0.60), f_pre, f_pre > f_mod),
    ("H2 modelo fica entre 25% e 45% do fim a fim", (0.25, 0.45), f_mod, True),
    ("H3 conversão lista->tensor custa entre 3% e 10% do fim a fim", (0.03, 0.10), f_conv, True),
    ("H4 média do timeit fica entre o p50 e o p95", (r["p50"], r["p95"]), media_timeit, True),
]
if linhas_pre:
    PREVISOES.append(("H5 linha do md5 responde por > 60% do pré-processamento (amostragem)",
                      (0.60, 1.0), f_md5 / f_pre_amostrado, True))

print(f"\n{'afirmação':<74} {'previsão':>15} {'medido':>9}  veredito")
print("-" * 112)
saida = []
for texto, (lo, hi), medido, extra in PREVISOES:
    ok = lo <= medido <= hi and extra
    fmt = (lambda v: f"{v:.1%}") if hi <= 1 else (lambda v: f"{v:.2f} ms")
    print(f"{texto:<74} {fmt(lo) + '–' + fmt(hi):>15} {fmt(medido):>9}  "
          f"{'CONFIRMADA' if ok else 'REFUTADA'}")
    saida.append({"afirmacao": texto, "previsto": [lo, hi], "medido": medido,
                  "veredito": "confirmada" if ok else "refutada"})

coleta.salvar_amostras(caminho("amostras_hipotese_timeit.csv"), {"medir_mesmo_chamado": amostras})
salvar_json("hipotese_ia.json", {"media_timeit_ms": media_timeit, "media_amostras_ms": media_amostras,
                                  "timeit_rodadas_s": tempos_timeit, "medir": r,
                                  "hipoteses": saida})
