# Otimização de Performance (PUC Minas / IEC)

Trabalhos da disciplina sobre o Tartaruga, o serviço de triagem de chamados
usado como estudo de caso (texto do chamado → prioridade P1 a P4, em CPU).

- `tartaruga_e_apoio/`: código fornecido pelo professor (não foi alterado)
- `trabalho1/`: Trabalho 1, diagnóstico de performance
- `trabalho2/`: Trabalho 2, intervenções no modelo
- `trabalho3/`: Trabalho 3, intervenções no sistema
- `trabalho4/`: Trabalho 4, relatório final, com tudo medido de novo
- `docs/`: orçamento de qualidade, protocolo e hipóteses da IA, registrados antes das medições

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

## Trabalho 3: intervenções no sistema

O pico passa para 1.600 req/s com o mesmo teto de US$ 150 por mês. A
configuração final usa 2 réplicas (US$ 140): pré-processamento compilado com
Numba, com a mesma saída de antes, e lote dinâmico sem espera, que atende de uma
vez até 8 chamados que já estão na fila. O p95 com o pico inteiro foi de 3,47 ms
e cada réplica aguenta ~5.400 req/s.

| Arquivo | O que faz |
|---|---|
| `pre_compilado.py` | pré-processamento em Numba, com o mesmo md5 |
| `servidor.py`, `replica.py` | o serviço em outro processo, as configurações e o cliente |
| `01_ponto_de_partida.py` | ficha, conferência da saída e tempo de cada parte |
| `02_curva_lote.py` | curva de lote, joelho e ponto de operação |
| `03_capacidade.py` | vazão máxima das configurações |
| `04_carga.py` | latência com chegadas de Poisson, com 1 e 2 réplicas |
| `05_qualidade.py`, `07_qualidade_por_lote.py` | predições e macro-F1 em cada lote e pelo serviço |
| `06_contrato_e_hipotese.py` | contrato e previsões da IA |
| `vigia_windows.ps1` | clock e uso dos outros programas durante a rodada |
| `resultados/`, `resultados_repeticao/` | rodada oficial e repetição (19/12/2026) |

A etapa 7 foi criada depois da rodada oficial. Ela não mede tempo, então rodei
só essa parte e juntei o resultado ao da oficial.

Para reproduzir (Linux ou WSL, com pelo menos 8 CPUs lógicas), no ambiente dos
trabalhos anteriores:

```bash
pip install numba==0.68.1
cd trabalho3
bash rodar_tudo.sh
```

Precisa do `trabalho2/artefatos/poda50_int8.pt`, que o
`trabalho2/02_compressao.py` gera. O uso do notebook por outros programas muda
muito os números, então feche tudo antes.

## Trabalho 4: relatório final

Mede tudo de novo com o mesmo protocolo, do baseline à configuração final, e
cria um portão de performance. Com 2 réplicas (US$ 140 por mês) e 1.600 req/s, o
p95 foi de 3,77 ms, para um limite de 4 ms. A margem é pequena: 4 das 10
repetições das duas rodadas passaram do limite.

| Arquivo | O que faz |
|---|---|
| `01_trajetoria.py` | baseline e cada mudança somada à anterior |
| `02_final.py` | configuração final no pico, qualidade e custo |
| `portao.py` | portão de performance: aprova ou reprova uma versão |
| `03_portao.py` | ruído, tolerância e teste do portão com pioras de propósito |
| `04_conferencia.py` | refaz as contas a partir dos CSVs |
| `servidor.py`, `replica.py`, `pre_final.py` | serviço, cliente e pré-processamento final |
| `portao-exemplo.yml` | exemplo para o GitHub Actions, não ativado |
| `resultados/`, `resultados_repeticao/` | rodada oficial e repetição (20/12/2026) |

A etapa 4 foi criada depois das duas rodadas. Ela não mede nada, só lê os CSVs.
O protocolo, registrado antes de medir, está em `docs/trabalho4-protocolo.md`.

Para reproduzir (Linux ou WSL, com pelo menos 8 CPUs lógicas, na tomada e com os
outros programas fechados), em cerca de 20 minutos:

```bash
pip install -r trabalho4/requirements-freeze.txt --extra-index-url https://download.pytorch.org/whl/cpu
cd trabalho4
bash rodar_tudo.sh
```

Só o portão, na versão atual: `python portao.py`.
