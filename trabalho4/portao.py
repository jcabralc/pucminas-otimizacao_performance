"""Portão de performance: mede a versão atual e reprova se ela violar o contrato ou piorar.

    python portao.py                 mede, compara com o histórico e sai com erro se reprovar
    python portao.py --aprovar       também guarda a medição no histórico, se passar
    python portao.py --config NOME   mede outra configuração do servidor (para testar o portão)
"""
import argparse
import json
import os
import sys

from comum import (AQUI, LAMBDA, MODELO_FINAL, UTILIZACAO_ALVO, carregar_modelo, conferir_maquina, np, preparar,
                   torch, tt)
from pre_final import preprocess_final
from replica import Replica, capacidade

HISTORICO = os.path.join(AQUI, "portao_historico.json")
JANELA, REPETICOES = 10, 3
# o mínimo por réplica é o que fecha a conta com 2 réplicas e 70% de utilização
CONTRATO = {**tt.CONTRATO, "throughput_req_s": LAMBDA / UTILIZACAO_ALVO}
_dados = {}


def queda_de_f1(arquivo):
    """Pior limite superior do IC entre os lotes de 1 a 8. Só depende do modelo."""
    if not _dados:
        b = preparar()
        textos, y = tt.gerar_tickets(tt.N_VERIFICACAO, tt.SEED + 1)
        X = torch.from_numpy(np.stack([preprocess_final(t) for t in textos]))
        _dados.update(X=X, y=np.array(y), ref=tt.prever(b.modelo.eval(), X))
    X, y, ref, modelo = _dados["X"], _dados["y"], _dados["ref"], carregar_modelo(arquivo)
    pior = -np.inf
    for k in range(1, 9):
        with torch.no_grad():
            p = np.concatenate([modelo(X[i:i + k]).argmax(1).numpy() for i in range(0, len(X), k)])
        pior = max(pior, tt.bootstrap_queda_f1(y, ref, p)["ic_sup_pp"])
    return float(pior)


def medir(config="final", semente=0):
    """p95 com 800 req/s e capacidade de uma réplica: mediana de 3 repetições."""
    textos = tt.gerar_tickets(tt.N_VERIFICACAO, tt.SEED + 1)[0]
    p95, cap = [], []
    with Replica(config) as r:
        for rep in range(REPETICOES):
            cap.append(capacidade(r, textos, segundos=1.0))
            g = tt.carga_aberta(r.pedir, LAMBDA, 3.0, trabalhadores=32, entradas=textos, aquecimento_s=0.5,
                                seed=1000 * semente + rep, imprimir=False)
            p95.append(np.percentile(g["latencias_ms"], 95))
    return {"p95_ms": float(np.median(p95)), "throughput_req_s": float(np.median(cap))}


def referencia(historico):
    if not historico:
        return None
    return {k: float(np.median([h[k] for h in historico[-JANELA:]])) for k in ("p95_ms", "throughput_req_s")}


def avaliar(config, arquivo, historico, tolerancia, queda, semente=0):
    """Mede até duas vezes: só reprova se falhar nas duas. Devolve (aprovado, tentativas)."""
    fixos = {"artefato_mb": os.path.getsize(arquivo) / 1e6, "queda_f1_pp": queda}
    tentativas = []
    for t in range(2):
        medido = {**medir(config, 2 * semente + t), **fixos}
        ok, falhas = tt.portao_performance(medido, referencia(historico), tolerancia, CONTRATO, imprimir=False)
        tentativas.append({"medido": medido, "aprovado": ok, "falhas": falhas})
        if ok:
            break
    return tentativas[-1]["aprovado"], tentativas


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="portão de performance")
    p.add_argument("--config", default="final")
    p.add_argument("--modelo", default=MODELO_FINAL)
    p.add_argument("--aprovar", action="store_true")
    a = p.parse_args()
    conferir_maquina()
    with open(HISTORICO, encoding="utf-8") as f:
        h = json.load(f)
    queda = queda_de_f1(a.modelo)  # usa todas as CPUs, então vem antes de separar o gerador
    os.sched_setaffinity(0, {4, 5, 6, 7})
    aprovado, tentativas = avaliar(a.config, a.modelo, h["medicoes"], h["tolerancia_pct"], queda)
    for t in tentativas:
        print({k: round(v, 2) for k, v in t["medido"].items()})
        for falha in t["falhas"]:
            print("  -", falha)
    print("PORTÃO: APROVADO" if aprovado else "PORTÃO: REPROVADO")
    if aprovado and a.aprovar:
        h["medicoes"] = (h["medicoes"] + [tentativas[-1]["medido"]])[-JANELA:]
        with open(HISTORICO, "w", encoding="utf-8") as f:
            json.dump(h, f, indent=1)
    sys.exit(0 if aprovado else 1)
