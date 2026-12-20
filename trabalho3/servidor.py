"""Processo de atendimento. Vários processos podem ler da mesma fila (um socket).

    python servidor.py <fd da fila> <prefixo das respostas> <configuração> <threads>
"""
import socket
import struct
import sys
import time

from comum import carregar_modelo, np, torch, tt
from pre_compilado import preprocess_compilado, preprocess_lote

N_MAX = 8  # maior microlote
RESPOSTA = struct.Struct("<BBdd")  # classe, tamanho do lote, início e fim


def main():
    fd, prefixo, config, threads = int(sys.argv[1]), sys.argv[2], sys.argv[3], int(sys.argv[4])
    torch.set_num_threads(threads)
    modelo = carregar_modelo()
    pre = tt.preprocess_rapido if config == "t2" else preprocess_compilado
    fila = socket.socket(fileno=fd)
    saida = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)

    def classes(X):
        with torch.no_grad():
            return modelo(torch.from_numpy(X)).argmax(1).tolist()

    # aquecimento só com textos de treino
    treino = tt.gerar_tickets()[0][:tt.N_TREINO]
    for t in treino:
        pre(t)
    for k in range(200):
        classes(pre(treino[k])[None])
    if config == "microlote":
        for k in range(200):
            classes(preprocess_lote(treino[k:k + 1 + k % N_MAX]))
    saida.sendto(b"pronto", f"\0{prefixo}-ctl")

    while True:
        pedidos = [fila.recv(65536)]
        inicio = time.perf_counter()
        if not pedidos[0]:
            return
        if config == "microlote":
            while len(pedidos) < N_MAX:  # leva o que já chegou, sem esperar
                try:
                    pedidos.append(fila.recv(65536, socket.MSG_DONTWAIT))
                except BlockingIOError:
                    break
            X = preprocess_lote([p[2:].decode() for p in pedidos])
        else:
            X = np.asarray(pre(pedidos[0][2:].decode()))[None]
        resposta = classes(X)
        fim = time.perf_counter()
        for p, c in zip(pedidos, resposta):
            cliente = int.from_bytes(p[:2], "little")
            saida.sendto(RESPOSTA.pack(c, len(pedidos), inicio, fim), f"\0{prefixo}-{cliente}")


main()
