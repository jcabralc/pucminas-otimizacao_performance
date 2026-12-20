"""Funções usadas por todos os scripts do trabalho 4."""
import glob
import json
import os
import sys
import warnings

AQUI = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.dirname(AQUI)
sys.path.insert(0, os.path.join(RAIZ, "tartaruga_e_apoio"))  # código do professor
sys.path.append(os.path.join(RAIZ, "trabalho3"))  # pre_compilado.py
warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import torch  # noqa: E402

import coleta  # noqa: E402
import tartaruga as tt  # noqa: E402

DIR_RESULTADOS = os.path.join(AQUI, "resultados")
MODELO_REF = os.path.join(RAIZ, "trabalho1", "artefatos", "modelo.pt")        # fp32, referência
DIR_T2 = os.path.join(RAIZ, "trabalho2", "artefatos")
MODELO_FP32 = os.path.join(DIR_T2, "fp32.pt")
MODELO_FINAL = os.path.join(DIR_T2, "poda50_int8.pt")                          # poda 50% + int8

DEMANDA = tt.DEMANDA_BLACK_FRIDAY_REQ_S  # 1.600 req/s
REPLICAS = 2                             # o que cabe em US$ 150 por mês
LAMBDA = DEMANDA / REPLICAS              # chegada por réplica
UTILIZACAO_ALVO = 0.70
CPUS_SERVICO = "2,3"                     # mesmo núcleo físico, como 2 vCPU


def na_tomada():
    """Lê direto do sistema: o psutil se confunde quando a bateria está cheia e não carrega."""
    fontes = glob.glob("/sys/class/power_supply/*/online")
    if not fontes:
        return True  # máquina sem bateria
    return any(open(f, encoding="utf-8").read().strip() == "1" for f in fontes)


def conferir_maquina():
    if not na_tomada():
        raise SystemExit("notebook na bateria: ligue na tomada antes de medir")
    if not os.path.exists(MODELO_FINAL):
        raise SystemExit("falta o modelo do trabalho 2: rode trabalho2/02_compressao.py")


def preparar():
    os.makedirs(DIR_RESULTADOS, exist_ok=True)
    return tt.Bancada().preparar(cache=MODELO_REF)


def carregar_modelo(arquivo=MODELO_FINAL):
    return torch.load(arquivo, weights_only=False).eval()


def caminho(nome):
    return os.path.join(DIR_RESULTADOS, nome)


def salvar_json(nome, dados):
    with open(caminho(nome), "w", encoding="utf-8") as f:
        json.dump(dados, f, ensure_ascii=False, indent=2, default=float)
    print(f"[gravado] resultados/{nome}")


def ler_json(nome):
    with open(caminho(nome), encoding="utf-8") as f:
        return json.load(f)


def estatisticas(ms):
    a = np.asarray(ms)
    p50, p95, p99 = np.percentile(a, [50, 95, 99])
    return {"n": len(a), "p50": float(p50), "p95": float(p95), "p99": float(p99),
            "media": float(a.mean()), "cv": float(a.std() / a.mean() * 100)}
