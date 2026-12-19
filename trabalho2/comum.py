"""Funções usadas por todos os scripts do trabalho 2."""
import argparse
import hashlib
import json
import logging
import os
import sys
import warnings

AQUI = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.dirname(AQUI)
sys.path.insert(0, os.path.join(RAIZ, "tartaruga_e_apoio"))  # código do professor

warnings.filterwarnings("ignore")
logging.getLogger().setLevel(logging.ERROR)

import numpy as np  # noqa: E402
import torch  # noqa: E402

import coleta  # noqa: E402
import tartaruga as tt  # noqa: E402

DIR_RESULTADOS = os.path.join(AQUI, "resultados")
DIR_ARTEFATOS = os.path.join(AQUI, "artefatos")
MODELO_REF = os.path.join(RAIZ, "trabalho1", "artefatos", "modelo.pt")  # fp32 do trabalho 1

THREADS = 2  # máquina do cliente: 2 vCPU
ARQUIVOS = {
    "fp32": "fp32.pt",
    "int8": "int8.pt",
    "poda50_int8": "poda50_int8.pt",
    "aluno512": "aluno512.pt",
    "ort_fp32": "ort_fp32.onnx",
    "ort_int8": "ort_int8.onnx",
}
NOMES = {
    "fp32": "PyTorch fp32 (referência)",
    "int8": "PyTorch int8 dinâmico",
    "poda50_int8": "Poda estruturada 50% + int8",
    "aluno512": "Destilação (aluno 512)",
    "ort_fp32": "ONNX Runtime fp32",
    "ort_int8": "ONNX Runtime int8",
}


def argumentos(descricao):
    p = argparse.ArgumentParser(description=descricao)
    p.add_argument("--n", type=int, default=200, help="amostras por variante")
    p.add_argument("--rodadas", type=int, default=10)
    p.add_argument("--aquecimento", type=int, default=5, help="por rodada")
    return p.parse_args()


def preparar():
    torch.set_num_threads(THREADS)
    os.makedirs(DIR_RESULTADOS, exist_ok=True)
    os.makedirs(DIR_ARTEFATOS, exist_ok=True)
    return tt.Bancada().preparar(cache=MODELO_REF)


def conferir_energia():
    """Na bateria o clock muda, então não mede."""
    import psutil
    bat = psutil.sensors_battery()
    if bat is not None and not bat.power_plugged:
        raise SystemExit("notebook na bateria: ligue na tomada antes de medir")


def caminho(nome):
    return os.path.join(DIR_RESULTADOS, nome)


def artefato(chave):
    return os.path.join(DIR_ARTEFATOS, ARQUIVOS[chave])


def mb(arquivo):
    return os.path.getsize(arquivo) / 1e6


def sha256(arquivo):
    h = hashlib.sha256()
    with open(arquivo, "rb") as f:
        for bloco in iter(lambda: f.read(1 << 20), b""):
            h.update(bloco)
    return h.hexdigest()


def salvar_json(nome, dados):
    with open(caminho(nome), "w", encoding="utf-8") as f:
        json.dump(dados, f, ensure_ascii=False, indent=2, default=float)
    print(f"[gravado] resultados/{nome}")


def ler_json(nome):
    with open(caminho(nome), encoding="utf-8") as f:
        return json.load(f)


def carregar_torch(chave):
    return torch.load(artefato(chave), weights_only=False).eval()


def logits_torch(modelo, X, lote):
    with torch.no_grad():
        return torch.cat([modelo(X[i:i + lote]) for i in range(0, len(X), lote)]).numpy()


def logits_ort(sessao, X, lote):
    X = X.numpy()
    return np.concatenate([sessao.run(None, {"entrada": X[i:i + lote]})[0]
                           for i in range(0, len(X), lote)])


def ic_p95(amostras, n=2000):
    a = np.asarray(amostras)
    rng = np.random.default_rng(tt.SEED)
    ps = np.percentile(a[rng.integers(0, len(a), (n, len(a)))], 95, axis=1)
    return [float(v) for v in np.percentile(ps, [2.5, 97.5])]


def resumir(nome, amostras):
    r = tt.resumo(nome, amostras, largura=40)
    r["p95_ic95"] = ic_p95(amostras)
    r["throughput_req_s"] = 1000 / r["p50"]
    return r


def comparar(variantes, entradas, n, rodadas, aquecimento):
    """Mede (nome, fn) em rodadas intercaladas e inverte a ordem a cada rodada.

    Na mesma rodada, todas as variantes recebem os mesmos chamados.
    """
    amostras = {nome: [] for nome, _ in variantes}
    por_rodada = n // rodadas
    passo = por_rodada + aquecimento
    for r in range(rodadas):
        ini = (r * passo) % len(entradas)
        bloco = list(entradas[ini:]) + list(entradas[:ini])
        for nome, fn in (variantes if r % 2 == 0 else variantes[::-1]):
            amostras[nome] += tt.medir(fn, n=por_rodada, aquecimento=aquecimento, entradas=bloco)
    return amostras
