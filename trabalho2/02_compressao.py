"""Etapa 2: gera os modelos comprimidos. Treino e ajuste fino usam só os dados de treino."""
import copy
import time

import torch.nn as nn
from torch.ao import quantization as tq

from comum import ARQUIVOS, artefato, caminho, logits_torch, mb, np, preparar, salvar_json, torch, tt

b = preparar()
Xv, yv = b.verificacao()


def int8(modelo):
    # uma escala por linha de pesos; a escala da ativação é calculada em cada chamada
    cfg = {nn.Linear: tq.per_channel_dynamic_qconfig}
    return tq.quantize_dynamic(copy.deepcopy(modelo).eval(), cfg, dtype=torch.qint8)


def n_parametros(modelo):
    return sum(p.numel() for p in modelo.parameters())


b.modelo.eval()
poda = tt.podar_estruturado(b.modelo, 0.5)
t0 = time.perf_counter()
aluno = tt.destilar(b.modelo, b.X_treino, b.y_treino, h=512)
t_destilar = time.perf_counter() - t0

modelos = {"fp32": b.modelo, "int8": int8(b.modelo), "poda50_int8": int8(poda), "aluno512": aluno}
info = {"motor_quantizado": torch.backends.quantized.engine, "tempo_destilacao_s": t_destilar,
        "parametros": {"fp32": n_parametros(b.modelo), "int8": n_parametros(b.modelo),
                       "poda50_int8": n_parametros(poda), "aluno512": n_parametros(aluno)},
        "poda50_fp32_mb": tt.tamanho_mb(poda), "disco_mb": {}}

logits = {}
for chave, modelo in modelos.items():
    torch.save(modelo, artefato(chave))
    info["disco_mb"][chave] = mb(artefato(chave))
    # lote 1, como no serviço: no int8 dinâmico a escala da ativação depende do lote
    logits[chave] = logits_torch(modelo, Xv, 1)
    print(f"{chave:<14} {info['disco_mb'][chave]:6.1f} MB  "
          f"F1 {tt.f1_macro(yv, logits[chave].argmax(1)):.4f}  ({ARQUIVOS[chave]})")

# a poda com ajuste fino em 5 sementes, para ver se o resultado é estável
predicoes_ajuste = {}
for semente in range(5):
    torch.manual_seed(semente)
    m = tt.treinar(tt.podar_estruturado(b.modelo, 0.5), b.X_treino, b.y_treino, epocas=1, lr=1e-4)
    predicoes_ajuste[f"semente_{semente}"] = logits_torch(int8(m), Xv, 1).argmax(1)
    print(f"poda 50% + ajuste + int8, semente {semente}: "
          f"F1 {tt.f1_macro(yv, predicoes_ajuste[f'semente_{semente}']):.4f}")

np.savez(artefato("fp32").replace("fp32.pt", "logits_torch.npz"), **logits)
np.savez(artefato("fp32").replace("fp32.pt", "predicoes_ajuste.npz"), **predicoes_ajuste)
np.save(artefato("fp32").replace("fp32.pt", "x_exemplo.npy"), b.x_exemplo.numpy())
salvar_json("compressao.json", info)
