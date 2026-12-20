"""Etapa 4: refaz as contas a partir dos CSVs e confere o formato pedido na aula 6."""
import csv
import math

from comum import caminho, ler_json, np, salvar_json, tt


def ler(nome):
    with open(caminho(nome), encoding="utf-8") as f:
        return list(csv.DictReader(f))


# margem do p95 no pico: IC de 95% sorteando repetições inteiras
grupos = {}
for l in ler("amostras_carga.csv"):
    grupos.setdefault(l["cenario"], {}).setdefault(l["repeticao"], []).append(float(l["latencia_ms"]))
rng, margem = np.random.default_rng(tt.SEED), {}
for nome, reps in grupos.items():
    v = [np.array(r) for r in reps.values()]
    boot = [np.percentile(np.concatenate([v[i] for i in rng.integers(0, len(v), len(v))]), 95)
            for _ in range(1000)]
    margem[nome] = {"p95": float(np.percentile(np.concatenate(v), 95)),
                    "ic95": [float(x) for x in np.percentile(boot, [2.5, 97.5])],
                    "p95_por_repeticao": [float(np.percentile(r, 95)) for r in v],
                    "acima_de_4ms_pct": float((np.concatenate(v) > 4).mean() * 100)}
    m = margem[nome]
    print(f"{nome:<14} p95 {m['p95']:.2f}  IC {np.round(m['ic95'], 2)}  repetições "
          f"{np.round(m['p95_por_repeticao'], 2)}")

# as verificações do notebook da aula 6
med = {}
for l in ler("medicoes.csv"):
    med.setdefault(l["config"], []).append(float(l["ms"]))
pred = ler("predicoes.csv")
y, ref, fim = (np.array([int(l[c]) for l in pred]) for c in ("y", "pred_ref", "pred_final"))
amb = ler_json("ambiente.json")
chaves = ["cpu", "vcpu", "memoria_gb", "so", "python", "torch", "threads", "data", "outros_processos"]
cv = {c: float(np.std(v) / np.mean(v) * 100) for c, v in med.items()}
q = tt.veredito_qualidade(y, ref, fim, nome="configuração final")
itens = {"n >= 100 em todas": all(len(v) >= 100 for v in med.values()),
         **{f"CV < 30% em {c}": v < 30 for c, v in cv.items()},
         "ficha completa": all(k in amb for k in chaves),
         "qualidade dentro do orçamento": q["conclusao"] == "DENTRO"}
for nome, ok in itens.items():
    print(f"[{'OK' if ok else 'FALTA'}] {nome}")

# base para o alerta de qualidade em produção: fração de P1 e limite para janelas de 1.000 chamados
p1 = float((fim == 0).mean())
limite = 3 * math.sqrt(p1 * (1 - p1) / 1000)
print(f"P1: {p1:.1%} dos chamados, alerta fora de ±{limite * 100:.1f} p.p. em janelas de 1.000")
salvar_json("conferencia.json", {"margem": margem, "cv": cv, "aula6": itens, "p1": p1, "limite_p1": limite,
                                 "tamanho_medio": float(np.mean([len(t) for t in tt.gerar_tickets()[0]]))})
