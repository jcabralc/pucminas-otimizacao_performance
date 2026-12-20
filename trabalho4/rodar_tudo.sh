#!/usr/bin/env bash
# Mede tudo do relatório final. Precisa de Linux ou WSL, com 8 CPUs lógicas.
# Uso: bash rodar_tudo.sh   (com o venv ativo, ou VENV=caminho/do/venv bash rodar_tudo.sh)
set -euo pipefail
cd "$(dirname "$0")"
if [ -n "${VENV:-}" ]; then export PATH="$VENV/bin:$PATH"; fi
export OMP_NUM_THREADS=2
mkdir -p resultados
pip freeze > requirements-freeze.txt
# os modelos ficam fora do git; gera se faltarem
if [ ! -f ../trabalho2/artefatos/poda50_int8.pt ] || [ ! -f ../trabalho2/artefatos/aluno512.pt ]; then
  (cd ../trabalho2 && python 02_compressao.py)
fi
{
  for etapa in 01_trajetoria 02_final 03_portao 04_conferencia; do
    echo "######## $etapa $(date -Is)"
    python "$etapa.py" 2>&1
  done
  echo "######## fim $(date -Is)"
} > resultados/log_rodada.txt 2>&1
