# Trabalho 3: orçamento, metas e protocolo

Registrado em 19/12/2026, antes de medir qualquer coisa do Trabalho 3.

## Metas

- **Demanda de pico:** 1.600 req/s. O teto de US$ 150/mês paga 2 réplicas de 2 vCPU (US$ 70 cada), então cada réplica recebe 800 req/s.
- **Latência:** p95 fim a fim de até 4 ms sob carga, contando desde o horário em que o chamado deveria chegar.
- **Utilização alvo:** até 70% da capacidade medida. Para 800 req/s, a réplica precisa de capacidade de pelo menos 1.143 req/s.
- **Qualidade:** queda de macro-F1 de até 1,0 p.p., no limite superior do IC de 95% (bootstrap pareado), em 4.000 chamados de verificação. Referência: modelo fp32 do Trabalho 1.
- **Artefato:** até 30 MB.

## Configuração

- Ponto de partida: a variante do Trabalho 2 (poda 50% + int8 no PyTorch, com `preprocess_rapido`).
- Preparação: compilar o pré-processamento com Numba mantendo o md5, para a saída ser idêntica e não precisar de retreino. O `preprocess_numba` da bancada, que exige retreino, só entra se esse caminho não chegar a 800 req/s com a folga.
- Intervenção: trocar 1 processo com 2 threads por 2 processos com 1 thread cada.

## Lote

- Curva com lotes de 1 a 256, n = 100 por lote.
- Joelho: primeiro lote em que dobrar o tamanho aumenta a vazão em menos de 25%.
- p95 fim a fim = (B - 1)/λ + p95 do pré-processamento + p95 do modelo no lote B, com λ = 800 req/s por réplica. O pré-processamento acontece na chegada, sobreposto à espera; só o do último chamado soma.
- Ponto de operação: o maior lote com p95 fim a fim de até 4 ms.

## Carga

- Gerador de malha aberta da bancada (`carga_aberta`), com chegadas de Poisson, em outro processo e em CPUs diferentes das do serviço.
- Serviço preso a 2 CPUs lógicas do mesmo núcleo físico (2 e 3). Gerador nas CPUs 4 a 7.
- Taxas de 400 a 1.600 req/s por réplica, 3 repetições por taxa, com configurações intercaladas e 1 s de aquecimento.
- Capacidade: vazão com clientes em malha fechada, sem intervalo entre pedidos.

## Rodadas

Depois de testar os scripts com execuções curtas, a primeira execução completa
é a oficial, qualquer que seja o resultado, e a segunda é a repetição. Uma
rodada só é descartada por falha dos scripts ou da máquina, e isso será dito no
relatório.

## Depois da resposta da IA, ainda antes de medir

A IA sugeriu outra intervenção: microlote oportunista, em 1 processo com 2
threads, que pega o que já está na fila (N = 8, T = 0). Ela entra na medição
junto com os 2 processos.

- Configurações: a do Trabalho 2; 1 processo e 2 threads com o pré-processamento compilado; 2 processos e 1 thread; microlote.
- Regra de escolha: entre as que cumprirem p95, folga e qualidade a 800 req/s, fica a de maior capacidade. Se a diferença de capacidade for menor que 5%, fica a mais simples.
- Verificação extra: 2 réplicas da configuração escolhida ao mesmo tempo, em núcleos diferentes, com 1.600 req/s no total.
- Diagnóstico extra: os 2 processos em núcleos físicos diferentes, para saber se o limite vem de dividir o mesmo núcleo.

## Depois dos testes curtos, antes da rodada oficial

Nos testes curtos a capacidade variou até 4 vezes de um minuto para outro. Dois
motivos: o navegador estava usando de 1 a 2 núcleos do notebook, e com tudo
ligado o clock caiu de cerca de 2,3 para 1,4 vez a frequência base. Por isso:

- A rodada só começa quando os outros programas do Windows somam menos de 0,8 núcleo em média por 30 s.
- O `vigia_windows.ps1` grava o clock e o uso dos outros programas durante a rodada toda, em `carga_do_windows.csv`.
- Se os outros programas passarem de 0,8 núcleo em média durante a rodada, ela conta como falha da máquina e é refeita. O critério não olha o resultado das configurações.
- Há uma pausa de 5 s entre as configurações, para o processador esfriar igual para todas.
