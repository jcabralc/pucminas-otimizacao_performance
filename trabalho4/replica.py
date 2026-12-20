"""Sobe uma réplica do serviço e faz o papel dos clientes."""
import itertools
import os
import random
import socket
import struct
import subprocess
import sys
import threading
import time

from comum import AQUI, CPUS_SERVICO

RESPOSTA = struct.Struct("<BB")
_serie = itertools.count()


class Replica:
    def __init__(self, config, cpus=CPUS_SERVICO, threads=2):
        self.prefixo = f"t4-{os.getpid()}-{next(_serie)}"
        self.fila, lado = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        ctl = self._socket("ctl")
        env = {**os.environ, "OMP_NUM_THREADS": str(threads), "NUMBA_NUM_THREADS": str(threads)}
        self.processo = subprocess.Popen(
            ["taskset", "-c", cpus, sys.executable, os.path.join(AQUI, "servidor.py"),
             str(lado.fileno()), self.prefixo, config, str(threads)],
            pass_fds=[lado.fileno()], env=env)
        lado.close()
        ctl.settimeout(180)
        ctl.recv(64)
        ctl.close()
        self._local = threading.local()
        self._ids = itertools.count()
        self.lotes = []  # tamanho do lote em que cada chamado foi atendido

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
        classe, k = RESPOSTA.unpack(loc.s.recv(16))
        self.lotes.append(k)
        return classe

    def memoria_mb(self):
        """Pico de memória do processo."""
        with open(f"/proc/{self.processo.pid}/status", encoding="utf-8") as f:
            return next(int(l.split()[1]) for l in f if l.startswith("VmHWM")) / 1024

    def fechar(self):
        self.fila.close()
        self.processo.wait(timeout=10)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.fechar()


def balancear(replicas, semente=0):
    """Cada chamado vai para uma réplica sorteada."""
    rng = random.Random(semente)
    return lambda texto: replicas[rng.randrange(len(replicas))].pedir(texto)


def capacidade(replica, textos, clientes=16, segundos=2.0, aquecimento=0.5):
    """Vazão máxima: cada cliente manda o próximo chamado assim que recebe a resposta."""
    fins, parar, prox = [], threading.Event(), itertools.count()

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
