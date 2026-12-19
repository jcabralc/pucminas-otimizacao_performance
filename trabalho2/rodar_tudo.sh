#!/usr/bin/env bash
# Roda as etapas em ordem, preso a 2 CPUs lógicas do mesmo núcleo físico (2 vCPU).
# Uso: bash rodar_tudo.sh   (com o venv ativo, ou VENV=caminho/do/venv bash rodar_tudo.sh)
set -euo pipefail
cd "$(dirname "$0")"
if [ -n "${VENV:-}" ]; then export PATH="$VENV/bin:$PATH"; fi
export OMP_NUM_THREADS=2
CPUS="${CPUS:-2,3}"
mkdir -p resultados
pip freeze > requirements-freeze.txt
{
  for etapa in 01_baseline 02_compressao 03_motor 04_memoria 05_ganho 06_qualidade 07_hipotese_ia; do
    echo "######## $etapa $(date -Is)"
    taskset -c "$CPUS" python "$etapa.py" 2>&1
  done
  echo "######## fim $(date -Is)"
} > resultados/log_rodada_oficial.txt 2>&1
