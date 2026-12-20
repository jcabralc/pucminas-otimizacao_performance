"""Etapa 2: a configuração final contra o contrato, com 1.600 req/s e 2 réplicas."""
import csv
import json
import os
import time

from comum import (DEMANDA, MODELO_FINAL, REPLICAS, UTILIZACAO_ALVO, caminho, carregar_modelo, conferir_maquina,
                   estatisticas, ler_json, np, preparar, salvar_json, torch, tt)
from pre_final import preprocess_final
from replica import Replica, balancear

REPETICOES, DURACAO, AQUECIMENTO = 5, 10.0, 1.0
EXTRAS, DURACAO_EXTRA = 3, 5.0
conferir_maquina()
b = preparar()
textos, y = tt.gerar_tickets(tt.N_VERIFICACAO, tt.SEED + 1)
y = np.array(y)
X = torch.from_numpy(np.stack([preprocess_final(t) for t in textos]))
ref = tt.prever(b.modelo.eval(), X)
indice = {t: i for i, t in enumerate(textos)}
if len(indice) < len(textos):
    raise SystemExit("há textos repetidos")

ACENTOS = str.maketrans("aeioucAEIOU", "áéíõúçÁÊÍÓÜ")
cenarios = {"pico": textos, "uma_replica": textos,
            "com_acento": [t.translate(ACENTOS) for t in textos],
            "texto_dobrado": [t + " " + t for t in textos]}

os.sched_setaffinity(0, {0, 1, 6, 7})
brutos, execucoes = [], []
respostas = [[] for _ in textos]  # tudo o que o serviço respondeu para cada chamado no pico


def rodar(nome, replicas, rep, duracao):
    for r in replicas:
        r.lotes.clear()
    mandar = balancear(replicas, rep)

    def fn(texto):
        classe = mandar(texto)
        if nome == "pico":
            respostas[indice[texto]].append(classe)
    g = tt.carga_aberta(fn, DEMANDA, duracao, trabalhadores=32, entradas=cenarios[nome],
                        aquecimento_s=AQUECIMENTO, poisson=True, seed=100 * rep + 1, imprimir=False)
    e = estatisticas(g["latencias_ms"])
    e.update(cenario=nome, repeticao=rep, vazao=g["vazao_req_s"], atraso_gerador_p99=g["atraso_gerador_p99_ms"],
             lote_medio=float(np.mean([k for r in replicas for k in r.lotes])))
    execucoes.append(e)
    brutos.append((nome, rep, g["latencias_ms"]))
    print(f"{nome:<14}{rep}  p50 {e['p50']:.2f}  p95 {e['p95']:.2f}  p99 {e['p99']:.2f}  CV {e['cv']:.0f}%  "
          f"{e['vazao']:.0f} req/s  gerador p99 {e['atraso_gerador_p99']:.2f}", flush=True)
    time.sleep(3)


with Replica("final", "2,3") as r1, Replica("final", "4,5") as r2:
    for rep in range(REPETICOES):
        rodar("pico", [r1, r2], rep, DURACAO)
    for rep in range(EXTRAS):
        rodar("uma_replica", [r1], rep, DURACAO_EXTRA)
        rodar("com_acento", [r1, r2], rep, DURACAO_EXTRA)
        rodar("texto_dobrado", [r1, r2], rep, DURACAO_EXTRA)

resumo = {}
print()
for nome in cenarios:
    e = estatisticas(np.concatenate([l for c, _, l in brutos if c == nome]))
    ex = [x for x in execucoes if x["cenario"] == nome]
    e.update(p95_min=min(x["p95"] for x in ex), p95_max=max(x["p95"] for x in ex),
             vazao=float(np.mean([x["vazao"] for x in ex])),
             lote_medio=float(np.mean([x["lote_medio"] for x in ex])),
             atraso_gerador_p99=max(x["atraso_gerador_p99"] for x in ex))
    resumo[nome] = e
    print(f"{nome:<14} n={e['n']}  p50 {e['p50']:.2f}  p95 {e['p95']:.2f} ({e['p95_min']:.2f} a {e['p95_max']:.2f})"
          f"  p99 {e['p99']:.2f}  CV {e['cv']:.0f}%  lote médio {e['lote_medio']:.2f}")

# qualidade: a primeira resposta do serviço a cada chamado sob carga, e cada lote possível
if not all(respostas):
    raise SystemExit("algum chamado ficou sem resposta no pico")
pred = np.array([r[0] for r in respostas])
qualidade = {"f1_ref": tt.f1_macro(y, ref), "respostas_diferentes": sum(len(set(r)) > 1 for r in respostas),
             "respostas_por_chamado": float(np.mean([len(r) for r in respostas])), "lotes": {}}
print()
v = tt.veredito_qualidade(y, ref, pred, nome="pelo serviço, com 1.600 req/s")
qualidade["servico"] = {**v, "alteradas": int((pred != ref).sum()), "f1": tt.f1_macro(y, pred)}
modelo = carregar_modelo()
torch.set_num_threads(2)
for k in range(1, 9):
    with torch.no_grad():
        p = np.concatenate([modelo(X[i:i + k]).argmax(1).numpy() for i in range(0, len(X), k)])
    v = tt.veredito_qualidade(y, ref, p, nome=f"lote {k}")
    qualidade["lotes"][k] = {**v, "alteradas": int((p != ref).sum())}
qualidade["pior_caso_pp"] = max([qualidade["servico"]["ic_sup_pp"]]
                                + [q["ic_sup_pp"] for q in qualidade["lotes"].values()])
print(f"chamados que receberam respostas diferentes entre as passagens: {qualidade['respostas_diferentes']}")

cap = ler_json("trajetoria.json")["final"]["capacidade"]
print("\n== contrato no pico de 1.600 req/s")
tt.avaliar_contrato(p95_ms=resumo["pico"]["p95"], throughput=cap * UTILIZACAO_ALVO,
                    artefato_mb=os.path.getsize(MODELO_FINAL) / 1e6, queda_f1_pp=qualidade["pior_caso_pp"],
                    demanda=DEMANDA)
custo = REPLICAS * tt.PRECO_HORA_USD * tt.HORAS_MES
print(f"custo com {REPLICAS} réplicas: US$ {custo:.2f}")

with open(caminho("amostras_carga.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["cenario", "repeticao", "latencia_ms"])
    for nome, rep, l in brutos:
        w.writerows((nome, rep, f"{x:.4f}") for x in l)
# formato da aula 6
with open(caminho("predicoes.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["y", "pred_ref", "pred_final"])
    w.writerows(zip(y.tolist(), ref.tolist(), pred.tolist()))
ficha = ler_json("ficha_ambiente.json")
with open(caminho("ambiente.json"), "w", encoding="utf-8") as f:
    json.dump({"cpu": ficha["cpu"], "vcpu": 2, "memoria_gb": float(ficha["ram"].split()[0]),
               "so": ficha["sistema"], "python": ficha["python"], "torch": ficha["torch"], "threads": 2,
               "data": time.strftime("%Y-%m-%d"),
               "outros_processos": "navegador fechado; uso dos outros programas em carga_do_windows.csv",
               "vazao_req_s": round(cap, 1)}, f, ensure_ascii=False, indent=1)
salvar_json("final.json", {"resumo": resumo, "execucoes": execucoes, "qualidade": qualidade, "custo": custo,
                           "repeticoes": REPETICOES, "duracao_s": DURACAO, "aquecimento_s": AQUECIMENTO})
