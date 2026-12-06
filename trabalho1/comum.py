"""Funções usadas por todos os scripts do trabalho 1."""
import argparse
import json
import os
import statistics
import sys
import warnings

AQUI = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.dirname(AQUI)
sys.path.insert(0, os.path.join(RAIZ, "tartaruga_e_apoio"))  # código do professor

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=UserWarning)

import numpy as np  # noqa: E402
import torch  # noqa: E402

import tartaruga as tt  # noqa: E402
import coleta  # noqa: E402

DIR_RESULTADOS = os.path.join(AQUI, "resultados")
DIR_ARTEFATOS = os.path.join(AQUI, "artefatos")
CACHE_MODELO = os.path.join(DIR_ARTEFATOS, "modelo.pt")  # evita retreinar a cada execução

N_PADRAO = 100
AQUEC_PADRAO = 10


def argumentos(descricao, **extra):
    p = argparse.ArgumentParser(description=descricao)
    p.add_argument("--threads", type=int, default=min(4, os.cpu_count() or 1))
    p.add_argument("--n", type=int, default=N_PADRAO, help="amostras por variante")
    p.add_argument("--aquecimento", type=int, default=AQUEC_PADRAO)
    for nome, kw in extra.items():
        p.add_argument(f"--{nome}", **kw)
    return p.parse_args()


def preparar(threads):
    torch.set_num_threads(threads)
    os.makedirs(DIR_RESULTADOS, exist_ok=True)
    os.makedirs(DIR_ARTEFATOS, exist_ok=True)
    return tt.Bancada().preparar(cache=CACHE_MODELO)


def caminho(nome):
    return os.path.join(DIR_RESULTADOS, nome)


def salvar_json(nome, dados):
    with open(caminho(nome), "w", encoding="utf-8") as f:
        json.dump(dados, f, ensure_ascii=False, indent=2, default=float)
    print(f"[gravado] resultados/{nome}")


def comparar(variantes, rodadas=5, n=20, aquecimento=3, entradas=None):
    """Mede as variantes (nome, fn) intercaladas em rodadas, como na aula 1.

    Assim uma perturbação da máquina no meio da medição afeta todas as
    variantes, e não só a que estava rodando. Com `entradas`, cada rodada
    começa num ponto diferente da lista, mas todas as variantes da mesma
    rodada recebem os mesmos chamados.
    """
    acumulado = {nome: [] for nome, _ in variantes}
    passo = n + aquecimento
    for r in range(rodadas):
        rodada = None
        if entradas is not None:
            ini = (r * passo) % len(entradas)
            rodada = list(entradas[ini:]) + list(entradas[:ini])
        for nome, fn in variantes:
            acumulado[nome] += tt.medir(fn, n=n, aquecimento=aquecimento,
                                        entradas=rodada)
    return acumulado


def p50(amostras):
    return statistics.median(amostras)


def amdahl(p, s=float("inf")):
    """Ganho total quando a fração p do tempo fica s vezes mais rápida."""
    return 1.0 / ((1.0 - p) + (p / s if s != float("inf") else 0.0))
