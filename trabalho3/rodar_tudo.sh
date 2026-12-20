#!/usr/bin/env bash
# Roda as etapas em ordem. O serviço usa as CPUs 2 e 3 (2 vCPU) e o gerador de carga, as outras.
# Uso: bash rodar_tudo.sh   (com o venv ativo, ou VENV=caminho/do/venv bash rodar_tudo.sh)
set -euo pipefail
cd "$(dirname "$0")"
if [ -n "${VENV:-}" ]; then export PATH="$VENV/bin:$PATH"; fi
mkdir -p resultados
pip freeze > requirements-freeze.txt
{
  for etapa in 01_ponto_de_partida 02_curva_lote; do
    echo "######## $etapa $(date -Is)"
    OMP_NUM_THREADS=2 taskset -c 2,3 python "$etapa.py" 2>&1
  done
  for etapa in 03_capacidade 04_carga 05_qualidade 06_contrato_e_hipotese 07_qualidade_por_lote; do
    echo "######## $etapa $(date -Is)"
    python "$etapa.py" 2>&1
  done
  echo "######## fim $(date -Is)"
} > resultados/log_rodada.txt 2>&1
