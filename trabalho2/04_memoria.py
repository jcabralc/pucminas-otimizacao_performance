"""Etapa 4: memória de cada variante, sempre em um processo novo (mediana de 3)."""
import json
import os
import statistics
import subprocess
import sys

from comum import AQUI, ARQUIVOS, artefato, mb, salvar_json

casos = [(c, "torch") for c in ARQUIVOS] + [("ort_fp32", "sem_torch"), ("ort_int8", "sem_torch")]
saida = {}
for chave, modo in casos:
    medidas = []
    for _ in range(3):
        r = subprocess.run([sys.executable, os.path.join(AQUI, "memoria_variante.py"),
                            artefato(chave), modo], capture_output=True, text=True, check=True)
        medidas.append(json.loads(r.stdout.strip().splitlines()[-1]))
    m = {k: statistics.median(x[k] for x in medidas) for k in medidas[0]}
    m["modelo_mb"] = m["rss_mb"] - m["antes_mb"]
    m["disco_mb"] = mb(artefato(chave))
    nome = chave if modo == "torch" else chave + "_sem_torch"
    saida[nome] = {**m, "medidas": medidas}
    print(f"{nome:<20} disco {m['disco_mb']:6.1f}  RSS {m['rss_mb']:6.0f}  "
          f"(modelo +{m['modelo_mb']:.0f})  pico {m['pico_mb']:6.0f} MB")
salvar_json("memoria.json", saida)
