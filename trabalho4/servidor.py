"""Processo de atendimento: lê chamados de um socket e responde a prioridade.

    python servidor.py <fd da fila> <prefixo das respostas> <configuração> <threads>
"""
import os
import socket
import struct
import sys

from comum import DIR_T2, MODELO_FINAL, MODELO_FP32, carregar_modelo, np, torch, tt
from pre_final import TABELA, preprocess_final, preprocess_lote

N_MAX = 8  # maior microlote
RESPOSTA = struct.Struct("<BB")  # classe e tamanho do lote
ALUNO = os.path.join(DIR_T2, "aluno512.pt")


def rapido(textos):
    return np.stack([tt.preprocess_rapido(t) for t in textos])


def sem_cache(textos):
    return np.stack([preprocess_final(t, np.zeros_like(TABELA)) for t in textos])


# configuração -> (pré-processamento, modelo, maior lote)
CONFIGS = {
    "baseline": (None, MODELO_FP32, 1),
    "pre_rapido": (rapido, MODELO_FP32, 1),
    "m2": (rapido, MODELO_FINAL, 1),
    "m3": (preprocess_lote, MODELO_FINAL, 1),
    "final": (preprocess_lote, MODELO_FINAL, N_MAX),
    # pioras de propósito, para testar o portão
    "sem_microlote": (preprocess_lote, MODELO_FINAL, 1),
    "pre_python": (rapido, MODELO_FINAL, N_MAX),
    "sem_cache": (sem_cache, MODELO_FINAL, N_MAX),
    "aluno512": (preprocess_lote, ALUNO, N_MAX),
    "fp32": (preprocess_lote, MODELO_FP32, N_MAX),
}


def main():
    fd, prefixo, config, threads = int(sys.argv[1]), sys.argv[2], sys.argv[3], int(sys.argv[4])
    torch.set_num_threads(threads)
    pre, arquivo, n_max = CONFIGS[config]
    modelo = carregar_modelo(arquivo)
    fila = socket.socket(fileno=fd)
    saida = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)

    if config == "baseline":
        # responder_baseline da bancada: vetor em lista, modo treino e com gradiente
        b = tt.Bancada(verbose=False)
        b.modelo = modelo

        def responder(textos):
            return [b.responder_baseline(t) for t in textos]
    else:
        def responder(textos):
            with torch.no_grad():
                return modelo(torch.from_numpy(pre(textos))).argmax(1).tolist()

    # aquecimento só com textos de treino
    treino = tt.gerar_tickets()[0][:tt.N_TREINO]
    if config != "baseline":
        for i in range(0, len(treino), 8):
            pre(treino[i:i + 8])
    for k in range(200):
        responder(treino[k:k + 1 + k % n_max])
    saida.sendto(b"pronto", f"\0{prefixo}-ctl")

    while True:
        pedidos = [fila.recv(65536)]
        if not pedidos[0]:
            return
        while len(pedidos) < n_max:  # leva o que já chegou, sem esperar
            try:
                pedidos.append(fila.recv(65536, socket.MSG_DONTWAIT))
            except BlockingIOError:
                break
        for p, c in zip(pedidos, responder([p[2:].decode() for p in pedidos])):
            cliente = int.from_bytes(p[:2], "little")
            saida.sendto(RESPOSTA.pack(c, len(pedidos)), f"\0{prefixo}-{cliente}")


main()
