#!/usr/bin/env bash
# Roda as 4 etapas em ordem e salva o log em resultados/.
# Uso: bash rodar_tudo.sh   (com o venv ativo, ou VENV=caminho/do/venv bash rodar_tudo.sh)
set -euo pipefail
cd "$(dirname "$0")"
if [ -n "${VENV:-}" ]; then export PATH="$VENV/bin:$PATH"; fi
mkdir -p resultados
pip freeze > requirements-freeze.txt
{
  for etapa in 01_baseline 02_profiling 03_verificacao 04_hipotese_ia; do
    echo "######## $etapa $(date -Is)"
    python "$etapa.py" --threads 4 2>&1 | grep -v USDT
  done
  echo "######## fim $(date -Is)"
} > resultados/log_rodada_oficial.txt 2>&1
