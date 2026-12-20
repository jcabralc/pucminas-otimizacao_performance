# Trabalho 4 (relatório final): protocolo

Registrado em 20/12/2026, antes das medições do Trabalho 4.

## Metas

- **Latência:** p95 fim a fim de até 4 ms, também com o pico de 1.600 req/s dividido entre as réplicas.
- **Capacidade:** 1.600 req/s com até 70% de utilização. Com 2 réplicas, pelo menos 1.143 req/s em cada uma.
- **Qualidade:** queda de macro-F1 de até 1,0 p.p. no limite superior do IC de 95% (bootstrap pareado), em 4.000 chamados, contra o modelo fp32 do Trabalho 1.
- **Artefato:** até 30 MB. **Custo:** até US$ 150 por mês, com réplicas de US$ 70,08.

## Configurações (cada uma soma uma mudança à anterior)

1. `baseline`: o serviço original.
2. `pre_rapido`: pré-processamento rápido da bancada e modelo em modo de inferência.
3. `m2`: mais poda de 50% e int8 (entrega do Trabalho 2).
4. `m3`: mais pré-processamento compilado.
5. `final`: mais microlote, com N = 8 e T = 0 (entrega do Trabalho 3).

Ajuste feito antes de medir: no Trabalho 3, textos com acento caíam no
pré-processamento antigo. Agora eles também usam o compilado. A saída tem de
ser idêntica à da bancada, e isso é conferido na etapa 1.

## Medições

- Todas as configurações passam pelo mesmo serviço, com 2 threads, presas às CPUs 2 e 3 (mesmo núcleo físico), e ficam ligadas ao mesmo tempo, recebendo carga uma de cada vez.
- Latência: um cliente, 10 rodadas de 100 chamados variados por configuração, em ordem sorteada.
- Capacidade: 16 clientes sem intervalo entre pedidos, 10 rodadas, em ordem sorteada.
- Ganho contra o baseline: razão dos p95 e das capacidades, com IC de 95% por bootstrap que sorteia rodadas inteiras.
- Final contra o contrato: 2 réplicas, 1.600 req/s no total, chegadas de Poisson em malha aberta, 5 repetições de 10 s com 1 s de aquecimento.
- Cenários extras, com a mesma carga e 3 repetições: uma réplica fora do ar, todos os textos com acento e textos com o dobro do tamanho.
- Qualidade: predições dadas pelo serviço durante a carga de 1.600 req/s, e também cada lote de 1 a 8. Vale o pior limite superior.

## Portão de performance

- Mede uma réplica: p95 com 800 req/s, capacidade, tamanho do arquivo e queda de macro-F1.
- Cada medida é a mediana de 3 repetições.
- Ruído: 20 execuções da versão atual. Tolerância = maior valor entre 10% e 2,5 x CV, usando o maior CV entre p95 e capacidade.
- Referência: mediana das últimas 10 medições aprovadas.
- Se reprovar, mede de novo uma vez. Só bloqueia se reprovar nas duas.
- Pioras de teste, que o portão deveria barrar: sem microlote, pré-processamento em Python, sem cache de n-gramas, modelo da destilação (fora do orçamento de qualidade no Trabalho 2) e modelo fp32 (94 MB). Se alguma passar, o relatório vai dizer.

## Rodadas

A primeira execução completa depois dos testes curtos é a oficial e a segunda é
a repetição. Vale a regra do Trabalho 3 para a máquina: começa com os outros
programas do Windows abaixo de 0,8 núcleo por 30 s, e a rodada é refeita se a
média passar disso.
