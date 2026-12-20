"""Sobe uma réplica do serviço e oferece o cliente usado pelo gerador de carga."""
import itertools
import os
import socket
import subprocess
import sys
import threading
import time

from comum import AQUI, CPUS_SERVICO
from struct import Struct

RESPOSTA = Struct("<BBdd")
# configuração -> (modo do servidor, processos, threads por processo)
CONFIGS = {
    "t2": ("t2", 1, 2),
    "1p2t": ("compilado", 1, 2),
    "2p1t": ("compilado", 2, 1),
    "microlote": ("microlote", 1, 2),
}
NOMES = {
    "t2": "Trabalho 2 (1 processo, 2 threads)",
    "1p2t": "Pré compilado, 1 processo, 2 threads",
    "2p1t": "Pré compilado, 2 processos, 1 thread",
    "microlote": "Pré compilado, microlote (N = 8, T = 0)",
}
PAUSA = 5.0  # entre uma configuração e outra, para o processador esfriar
_serie = itertools.count()


class Replica:
    def __init__(self, config, cpus=CPUS_SERVICO):
        modo, processos, threads = CONFIGS[config]
        self.prefixo = f"t3-{os.getpid()}-{next(_serie)}"
        self.fila, lado_servidor = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        ctl = self._socket("ctl")
        env = {**os.environ, "OMP_NUM_THREADS": str(threads), "NUMBA_NUM_THREADS": str(threads)}
        self.processos = [subprocess.Popen(
            ["taskset", "-c", cpus, sys.executable, os.path.join(AQUI, "servidor.py"),
             str(lado_servidor.fileno()), self.prefixo, modo, str(threads)],
            pass_fds=[lado_servidor.fileno()], env=env) for _ in range(processos)]
        lado_servidor.close()
        ctl.settimeout(120)
        for _ in range(processos):
            ctl.recv(64)
        ctl.close()
        time.sleep(PAUSA)
        self._local = threading.local()
        self._ids = itertools.count()
        self.registros = []  # (tamanho do lote, tempo de serviço em ms)

    def _socket(self, nome):
        s = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        s.bind(f"\0{self.prefixo}-{nome}")
        return s

    def pedir(self, texto):
        """Manda um chamado e espera a prioridade. Cada thread tem o seu endereço."""
        loc = self._local
        if not hasattr(loc, "s"):
            i = next(self._ids)
            loc.cab, loc.s = i.to_bytes(2, "little"), self._socket(i)
        self.fila.send(loc.cab + texto.encode())
        classe, k, ini, fim = RESPOSTA.unpack(loc.s.recv(64))
        self.registros.append((k, (fim - ini) * 1000))
        return classe

    def fechar(self):
        self.fila.close()
        for p in self.processos:
            p.wait(timeout=10)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.fechar()


def capacidade(replica, textos, clientes=16, segundos=4.0, aquecimento=1.0):
    """Vazão máxima: clientes em malha fechada, cada um com sempre um pedido em andamento."""
    fins, parar = [], threading.Event()
    prox = itertools.count()

    def cliente():
        while not parar.is_set():
            replica.pedir(textos[next(prox) % len(textos)])
            fins.append(time.perf_counter())

    t0 = time.perf_counter()
    ts = [threading.Thread(target=cliente) for _ in range(clientes)]
    for t in ts:
        t.start()
    time.sleep(aquecimento + segundos)
    parar.set()
    for t in ts:
        t.join()
    ini = t0 + aquecimento
    return sum(ini <= f < ini + segundos for f in fins) / segundos
