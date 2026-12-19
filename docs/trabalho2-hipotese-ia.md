# Trabalho 2: hipótese da IA

Registrada em 19/12/2026 às 15:05, antes de comprimir ou medir qualquer variante.

- **Ferramenta:** Claude Code (Claude Opus 5.5), linha de comando, em uma conversa nova.
- **Contexto que ela tinha:** só o prompt abaixo. A conversa rodou em uma pasta vazia e sem ferramentas, portanto sem o código, a ementa e os notebooks das aulas.
- **Como foi feita:** o prompt foi escrito e enviado pelo Claude Code da sessão de trabalho, a meu pedido.
- **Sessão:** `3ef339e8-b8c3-4352-ab87-f2583b84cbac`

## Prompt

> Tenho um serviço em Python que classifica chamados de suporte em 4 prioridades (P1 a P4), um chamado por vez, só em CPU. Quero otimizar o modelo. Responda só com o que está aqui, sem rodar nada.
>
> Sistema:
> - Entrada: texto de ~1.750 caracteres -> vetor denso de 4096 floats (contagem de n-gramas de caracteres com hashing, normalizada em L2; a maioria das posições é zero ou pequena).
> - Modelo em PyTorch 2.15 (CPU): Sequential(Linear(4096,2560), ReLU, Linear(2560,2560), ReLU, Linear(2560,2560), ReLU, Linear(2560,4)). São 23,6 milhões de parâmetros, 94,4 MB em fp32. Treinado com 2.400 chamados, 6 épocas, Adam. Há 8% de ruído de rótulo. Macro-F1 de 0,913 em 4.000 chamados de verificação.
> - Medi antes, com 4 threads em um Intel i7-1065G7 (AVX-512 com VNNI): fim a fim com p50 de 10,3 ms e p95 de 16,4 ms; 57% do tempo é pré-processamento em Python puro e 41% é o modelo (~4 ms). O modelo lê os pesos a ~21 GB/s, com ~0,5 FLOP por byte, então parece limitado por memória.
> - Já existe uma versão do pré-processamento com a mesma saída que leva ~1 ms.
>
> Alvo: máquina do cliente com 2 vCPU (2 threads), 4 GB de RAM, sem GPU.
> Contrato: p95 fim a fim <= 4 ms; >= 400 req/s por réplica (1000/p50); arquivo do modelo <= 30 MB; queda de macro-F1 <= 1,0 p.p., com o limite superior do IC de 95% (bootstrap pareado) dentro disso.
>
> Pergunta: qual otimização do MODELO você aplicaria primeiro e por quê? Compare com poda estruturada de 50% dos neurônios (com e sem 1 época de ajuste fino), destilação para um aluno de largura 512 e troca do motor para ONNX Runtime.
>
> Termine com uma lista numerada de 5 a 7 previsões mensuráveis, cada uma com faixa numérica, para eu conferir medindo com 2 threads. Inclua: ganho de latência só do modelo com a sua sugestão, tamanho do arquivo, queda de F1, ganho do ONNX Runtime fp32 sobre o PyTorch fp32, ONNX Runtime int8 contra PyTorch int8, queda de F1 da destilação e se o contrato fim a fim é cumprido.
> Responda em português, em até 450 palavras.

## Resposta completa

> **Recomendação: quantização dinâmica int8 das camadas Linear** (pesos int8 por canal, ativações quantizadas em tempo de execução).
>
> **Por quê**
> - O gargalo é ler pesos: 94,4 MB a 21 GB/s dão ~4,5 ms, coerente com os ~4 ms medidos. Em int8 são ~23,6 MB, ou ~1,1 ms no limite da banda.
> - O arquivo cai para menos de 30 MB.
> - Não exige retreino, e o erro de arredondamento raramente muda o argmax entre 4 classes.
> - O VNNI acelera a conta int8. Confirme que a CPU do cliente o tem; sem ele, o ganho diminui.
>
> **Comparação** (parâmetros calculados; o resto é estimativa)
>
> | Opção | Parâmetros | Arquivo | Avaliação |
> |---|---|---|---|
> | int8 | 23,6 M | ~23,6 MB | Menor risco, ganho de ~3x |
> | Poda de 50%, sem ajuste | 8,5 M | ~34 MB | Ganho de ~2,5x; F1 imprevisível; **estoura 30 MB** |
> | Poda de 50% + 1 época | 8,5 M | ~34 MB | Recupera o F1, mas ainda exige int8 pelo tamanho |
> | Aluno de largura 512 | 2,6 M | ~10,5 MB | O mais rápido (≥ 7x); exige treino e nova validação |
> | ONNX Runtime fp32 | 23,6 M | ~94 MB | Lê os mesmos bytes: quase sem ganho |
>
> A destilação tem o maior potencial, pois a rede parece superdimensionada para 2.400 chamados. Deixo-a como segundo passo: o aluno pode herdar erros do professor, e o ideal é ter chamados extras sem rótulo. O ONNX Runtime é complemento do int8, não substituto.
>
> **Contrato:** 400 req/s exige p50 ≤ 2,5 ms. Com ~1 ms de pré-processamento e ~0,2 ms de sobrecarga, sobram ~1,3 ms para o modelo. O int8 fica no limite. **Sem o pré-processamento novo, nenhuma opção de modelo cumpre o contrato**, pois só o atual leva ~5,9 ms. Se a latência falhar, aplique aluno de 512 + int8.
>
> **Previsões (2 threads, lote 1, i7-1065G7)**
> 1. **Latência só do modelo, PyTorch int8 contra fp32:** ganho de 2,5 a 4,0x, com p50 int8 de 1,1 a 1,7 ms.
> 2. **Arquivo int8:** 23,5 a 24,5 MB.
> 3. **Queda de macro-F1 do int8:** -0,2 a +0,3 p.p., com limite superior do IC de 95% ≤ 0,5 p.p.
> 4. **ONNX Runtime fp32 sobre PyTorch fp32:** 0,9 a 1,2x.
> 5. **ONNX Runtime int8 sobre PyTorch int8:** 0,9 a 1,4x.
> 6. **Destilação para 512 (fp32):** queda de F1 de -0,3 a +1,0 p.p. O limite superior do IC pode passar de 1,0 p.p.
> 7. **Contrato fim a fim, int8 + pré-processamento de ~1 ms:** p50 de 2,2 a 2,9 ms (345 a 455 req/s) e p95 de 3,3 a 4,6 ms. Tamanho e F1 devem passar; para o contrato completo, estimo ~50% de chance. Com aluno de 512 + int8, p50 de 1,2 a 1,7 ms e latência cumprida com folga.
>
> As previsões 1 e 7 são as mais incertas: dependem da banda de memória com 2 threads, e 2 vCPU podem ser um único núcleo físico. Meça na máquina do cliente antes de decidir.
