# Trabalho 3: hipótese da IA

Registrada em 19/12/2026 às 18:42, antes de medir qualquer coisa do Trabalho 3.

- **Ferramenta:** Claude Code (Claude Opus 5.5), linha de comando, em uma conversa nova.
- **Contexto que ela tinha:** só o prompt abaixo. A conversa rodou em uma pasta vazia e sem ferramentas, portanto sem o código, a ementa e os notebooks das aulas.
- **Como foi feita:** o prompt foi escrito e enviado pelo Claude Code da sessão de trabalho, a meu pedido.
- **Sessão:** `9a217f37-8233-41f8-bbca-331415bb1bd5`

## Prompt

> Tenho um serviço em Python que classifica chamados de suporte em 4 prioridades, só em CPU. Preciso atender um pico 4 vezes maior gastando o mesmo. Responda só com o que está aqui, sem rodar nada.
>
> Serviço, um chamado por vez:
> 1. Pré-processamento: texto de ~1.750 caracteres -> limpeza, ~5.000 n-gramas de 3 a 5 caracteres, cada um vira um índice por md5 (com cache) -> vetor de 4096 floats. Em Python, com 1 thread, leva 1,0 ms (p50).
> 2. Modelo: MLP podado e em int8 dinâmico no PyTorch 2.15 (4096 -> 1280 -> 1280 -> 1280 -> 4; 8,5 milhões de parâmetros, 8,6 MB). Com 2 threads, leva 0,47 ms (p50) e 0,73 ms (p95).
> Fim a fim: p50 de 1,53 ms e p95 de 2,28 ms, sem concorrência. Com 1 processo, são 655 req/s.
>
> Máquina de cada réplica: 2 vCPU, que são 2 threads lógicas do MESMO núcleo físico (Intel i7-1065G7, AVX-512 com VNNI), 4 GB de RAM, sem GPU. Custa US$ 70 por mês.
> Metas: 1.600 req/s no pico; até US$ 150 por mês, ou seja, 2 réplicas com 800 req/s cada; p95 fim a fim <= 4 ms sob carga com chegadas de Poisson, contando a espera na fila; utilização de até 70% da capacidade; sem perder qualidade.
>
> Plano: (a) compilar o pré-processamento com Numba, com a mesma saída; estimo de 0,2 a 0,4 ms, mas ainda não medi; (b) trocar 1 processo com 2 threads por 2 processos com 1 thread cada, que puxam chamados da mesma fila.
>
> Perguntas:
> 1. O plano (b) é a melhor intervenção de concorrência aqui? O que você sugeriria para o pico, além de (a)? Dê uma sugestão principal que eu consiga implementar e medir nesta máquina.
> 2. Termine com uma lista numerada de 6 a 8 previsões mensuráveis, cada uma com faixa numérica, todas já com o pré-processamento compilado. Inclua: capacidade (req/s) com 1 processo e 2 threads; capacidade com 2 processos e 1 thread; razão entre as duas; p95 e p99 sob carga a 800 req/s com 2 processos; maior lote que cabe em 4 ms a 800 req/s, se o lote esperar encher; e o efeito da sua sugestão principal.
>
> Responda em português, em até 500 palavras.

## Resposta completa

> **1. O plano (b) não é a melhor intervenção.** As 2 vCPU dividem o mesmo núcleo, com as mesmas unidades VNNI, L2 e banda de memória. Os pesos (8,6 MB) não cabem na L2 (512 KB) nem por inteiro na L3 (8 MB). Percorrer 8,6 MB em 0,47 ms equivale a ~18 GB/s, o que sugere que o modelo é limitado por memória, e não por cálculo. Dois processos leriam os pesos duas vezes, disputando a mesma banda. O ganho viria quase só do pré-processamento.
>
> **Sugestão principal: microlote oportunista, sem espera, em 1 processo com 2 threads.**
> - Quando o modelo fica livre, pegue tudo o que está na fila, até 8 chamados. Se houver só 1, processe 1.
> - Pré-processe o lote com Numba (`prange`, 2 threads) e faça um único forward.
> - Cada leitura dos pesos passa a servir vários chamados. O lote cresce só quando há fila.
>
> **Cuidados**
> - **Qualidade:** na quantização dinâmica do PyTorch, a escala das ativações é calculada sobre o lote inteiro, então a saída de um chamado pode mudar conforme os vizinhos. Compare as classes com as do lote 1 em dados reais. Se divergirem, use quantização estática calibrada e valide-a de novo.
> - **Numba:** `hashlib` não funciona em modo nopython. Recalcular ~5.000 md5 custaria cerca de 0,5 ms, acima da sua estimativa. Mantenha o cache, com n-gramas codificados como inteiros, e calcule md5 só para os ausentes.
>
> **Como medir:** primeiro, o tempo do modelo com lotes 1, 2, 4 e 8. Se o lote 4 custar perto de 4 vezes o lote 1, minha hipótese está errada. Depois, compare as três configurações com chegadas de Poisson a 800 req/s, com o gerador de carga em outra máquina.
>
> A meta de 70% exige capacidade de pelo menos **1.143 req/s por réplica** (800 / 0,7).
>
> **2. Previsões** (estimativas, não medições; pré-processamento compilado em ~0,3 ms)
>
> 1. Capacidade com 1 processo e 2 threads, sem lote: **1.050 a 1.350 req/s** (central: 1.200). Fica no limite da meta.
> 2. Capacidade com 2 processos e 1 thread cada: **1.050 a 1.550 req/s** (central: 1.300).
> 3. Razão entre as duas (2 processos / 1 processo): **0,9 a 1,25** (central: 1,08), longe de 2.
> 4. p95 a 800 req/s com 2 processos, incluindo a fila: **2,8 a 4,8 ms** (central: 3,6). Pode estourar os 4 ms.
> 5. p99 nas mesmas condições: **4 a 8 ms** (central: 5,5).
> 6. Maior lote que cabe em 4 ms a 800 req/s, se esperar encher: **2 a 3**. As chegadas têm intervalo médio de 1,25 ms. Com 3, o primeiro chamado espera 2,5 ms em média, mais ~1,3 ms de serviço. Isso só cabe na média; pelo p95, até 2 fica no limite.
> 7. Tempo do modelo com lote 4: **1,3 a 2,2 vezes** o do lote 1, ou seja, 0,15 a 0,26 ms por chamado, contra 0,47 ms.
> 8. Efeito da sugestão principal: capacidade saturada de **1.600 a 2.500 req/s** (central: 2.000), **1,4 a 2,0 vezes** a do item 1. A 800 req/s, p95 de **1,7 a 3,0 ms**, com lote médio de apenas 1 a 2.
>
> Se 7 e 8 se confirmarem, 2 réplicas (US$ 140 por mês) atendem 1.600 req/s usando 32% a 50% da capacidade.
