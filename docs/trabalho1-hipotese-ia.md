# Trabalho 1: hipótese da IA

Registrada em 29/11/2026, antes de qualquer medição, e depois conferida com o
`trabalho1/04_hipotese_ia.py`.

- **Ferramenta:** Claude Code (Claude Opus 5.5), extensão do VS Code.
- **Contexto que ela tinha:** o código do `tartaruga.py` e do `coleta.py`, a ementa e os notebooks das aulas. Nenhuma medição.
- **Prompt:** "Analise o projeto e diga onde está o gargalo do serviço Tartaruga e como medir."

**Resposta (trecho):**

> "O serviço `responder_baseline` tem quatro etapas: `preprocess_lento` → `torch.tensor([lista])` → modelo em modo treino (com grafo de gradiente) → `argmax`. O pré-processamento deve ser o maior componente, porque calcula um md5 por n-grama (cerca de 5 mil n-gramas por chamado), mas não deve passar de 60% do tempo: o modelo lê 94 MB de pesos por chamada e é limitado por memória. Por isso nenhum componente sozinho deve ter teto de Amdahl suficiente para o ganho de cerca de 5x que o contrato exige. A conversão de uma lista Python de 4096 floats para tensor é um custo que costuma ser esquecido."

## Previsões e resultado

| # | Afirmação | Previsão | Medido (06/12) | Medido (05/12) | Veredito |
|---|---|---|---|---|---|
| H1 | Pré-processamento é o maior componente | 40% a 60% | 56,7% | 58,0% | confirmada |
| H2 | Modelo (modo treino) | 25% a 45% | 40,8% | 39,4% | confirmada |
| H3 | Conversão lista → tensor | 3% a 10% | 2,2% | 2,3% | **refutada** |
| H4 | Média do `timeit` fica entre o p50 e o p95 | entre p50 e p95 | 13,72 ms (p50 11,74; p95 15,18) | 11,36 ms (10,29; 13,47) | confirmada |
| H5 | Linha do md5 dentro do pré-processamento | > 60% | 80% | 78% | confirmada |

A H4 testa a sugestão comum de "medir com `timeit` e tirar a média". A média
fica entre o p50 e o p95, mas o contrato é em p95, então ela não serve para
saber se o contrato é cumprido.
