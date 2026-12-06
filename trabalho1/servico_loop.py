"""Roda o serviço em laço para o py-spy observar (o 03 chama este script).

    py-spy record --idle -o resultados/pyspy.svg -- python servico_loop.py 8 4
"""
import sys
import time

from comum import preparar

duracao = float(sys.argv[1]) if len(sys.argv) > 1 else 8.0
threads = int(sys.argv[2]) if len(sys.argv) > 2 else 4
b = preparar(threads)
for t in b.textos_teste[:10]:          # aquecimento
    b.responder_baseline(t)
fim = time.perf_counter() + duracao
k = 0
while time.perf_counter() < fim:
    b.responder_baseline(b.textos_teste[k % len(b.textos_teste)])
    k += 1
print(f"{k} chamados atendidos em {duracao:.0f} s")
