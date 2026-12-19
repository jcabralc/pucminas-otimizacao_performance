# Otimização de Performance (PUC Minas / IEC)

Trabalhos da disciplina sobre o Tartaruga, o serviço de triagem de chamados
usado como estudo de caso (texto do chamado → prioridade P1 a P4, em CPU).

- `tartaruga_e_apoio/`: código fornecido pelo professor (não foi alterado)
- `trabalho1/`: Trabalho 1, diagnóstico de performance
- `trabalho2/`: Trabalho 2, intervenções no modelo
- `docs/`: orçamento de qualidade e hipóteses da IA, registrados antes das medições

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

## Trabalho 2: intervenções no modelo

O alvo agora é uma máquina de 2 vCPU e 4 GB. A melhor variante foi a poda de
50% dos neurônios + int8, com o pré-processamento rápido: p95 de ~2,3 ms,
~650 req/s e arquivo de 8,6 MB. A qualidade ficou dentro do orçamento (queda
de no máximo 0,05 p.p. no limite do IC de 95%).

| Arquivo | O que faz |
|---|---|
| `01_baseline.py` | baseline com 2 threads e nova ficha de ambiente |
| `02_compressao.py` | int8, poda estruturada + int8 e destilação |
| `03_motor.py` | exportação para ONNX, int8 no ONNX Runtime e equivalência |
| `04_memoria.py`, `memoria_variante.py` | memória, um processo por variante |
| `05_ganho.py` | latência intercalada, só do modelo e fim a fim |
| `06_qualidade.py` | bootstrap pareado, McNemar, F1 por classe e contrato |
| `07_hipotese_ia.py` | previsões da IA contra a medição |
| `resultados/` | rodada oficial (19/12/2026) |
| `resultados_validacao/`, `resultados_repeticao/` | as outras duas rodadas completas |

Para reproduzir, com o mesmo ambiente do Trabalho 1:

```bash
cd trabalho2
bash rodar_tudo.sh
```

O script usa o modelo fp32 de `trabalho1/artefatos/` (treina se não existir) e
prende o processo às CPUs 2 e 3. Para usar outras: `CPUS=0,1 bash rodar_tudo.sh`.
Precisa de Linux ou WSL.
