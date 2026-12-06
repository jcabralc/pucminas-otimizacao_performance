# Otimização de Performance (PUC Minas / IEC)

Trabalhos da disciplina sobre o Tartaruga, o serviço de triagem de chamados
usado como estudo de caso (texto do chamado → prioridade P1 a P4, em CPU).

- `tartaruga_e_apoio/`: código fornecido pelo professor (não foi alterado)
- `trabalho1/`: Trabalho 1, diagnóstico de performance
- `docs/trabalho1-hipotese-ia.md`: registro da hipótese da IA, feito antes das medições

## Trabalho 1: diagnóstico

O serviço não cumpre o contrato. O p95 é de ~16 ms (alvo de 4 ms), e o
throughput de uma réplica é de ~98 req/s (alvo de 400). Ele viola latência,
throughput, custo e tamanho do modelo.

O tempo se divide entre o pré-processamento (~57%) e o modelo (~41%). No
pré-processamento, a maior parte vai para o md5 calculado em cada n-grama.

| Arquivo | O que faz |
|---|---|
| `01_baseline.py` | baseline com n = 100 (chamado repetido e variados), ficha de ambiente, F1, contrato e custo |
| `02_profiling.py` | fração de cada etapa e teto de Amdahl; cProfile; torch.profiler |
| `03_verificacao.py` | segundo método: remover/substituir componentes; amostrador e py-spy |
| `04_hipotese_ia.py` | compara as previsões da IA com o que foi medido |
| `servico_loop.py` | serviço em laço para o py-spy |
| `rodar_tudo.sh` | roda as 4 etapas em ordem |
| `resultados/` | rodada usada no relatório (06/12/2026): CSVs com todas as amostras, JSONs, perfis e log |
| `resultados_rodada_2026-12-05/` | rodada completa anterior, usada para conferir a reprodutibilidade |
| `resultados_tentativa1/`, `resultados_tentativa2/`, `resultados_validacao_bateria/` | rodadas descartadas (motivos no relatório, seção 7) |

### Como reproduzir

Medi no WSL2 (Ubuntu), num i7-1065G7, com 4 threads e o notebook na tomada.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r tartaruga_e_apoio/requirements.txt py-spy
cd trabalho1
bash rodar_tudo.sh
```

Na primeira execução o modelo é treinado e salvo em `trabalho1/artefatos/`
(94 MB, fora do git), o que leva 1 a 2 minutos. Cada etapa também roda
sozinha, por exemplo `python 01_baseline.py --threads 4`. Todas aceitam
`--n` e `--aquecimento`. As versões exatas dos pacotes estão em
`trabalho1/requirements-freeze.txt`.

No Windows os scripts rodam, mas sem o amostrador por SIGALRM.
