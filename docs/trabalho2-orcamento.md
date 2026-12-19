# Trabalho 2: orçamento de qualidade e protocolo

Registrado em 19/12/2026, antes de comprimir ou medir qualquer variante.

## Orçamento

- **Queda máxima:** 1,0 p.p. de macro-F1 (o mesmo do Trabalho 1).
- **Conjunto:** 4.000 chamados de verificação (`Bancada.verificacao()`, semente 43), nunca usados em treino, ajuste fino ou calibração.
- **Confiança:** 95%, bootstrap pareado com 2.000 reamostras.
- **Referência fixa:** o modelo fp32 do Trabalho 1 (`trabalho1/artefatos/modelo.pt`).

Dentro: o limite superior do IC é de até 1,0 p.p. Fora: o limite inferior passa
de 1,0 p.p. Inconclusivo: o IC cruza 1,0 p.p.

O conjunto tem 4.000 chamados porque, com os 800 de teste, o IC da queda pode
ficar mais largo que o próprio orçamento.

## Variantes

1. int8 dinâmico no PyTorch
2. poda estruturada de 50% + int8, sem ajuste fino e com 1 época de ajuste em 5 sementes
3. destilação para um aluno de largura 512
4. ONNX Runtime fp32 (só troca o motor)
5. ONNX Runtime int8 dinâmico (compressão + motor)

A poda sem ajuste é a que entra na medição de tempo. As 5 sementes servem para
ver se o ajuste fino é estável, não para escolher a melhor.

## Medição

- Alvo: máquina de 2 vCPU e 4 GB. Processo preso a 2 CPUs lógicas do mesmo núcleo físico (2 e 3), 2 threads no PyTorch e no ONNX Runtime.
- n = 200 por variante, 10 rodadas intercaladas de 20, com 5 chamadas de aquecimento por rodada, em ordem alternada.
- Mesmos chamados para todas as variantes. Latência só do modelo e fim a fim.
- Memória: um processo novo por variante.
- Tolerância do ONNX Runtime fp32: `np.allclose` com atol = 1e-4 e rtol = 0 nos logits. O int8 muda os pesos, então é julgado pelo orçamento de qualidade.

## Rodadas

Acrescentado em 19/12/2026, depois da rodada de validação e antes da oficial: a
primeira execução completa dos scripts é a validação, a segunda é a oficial
(qualquer que seja o resultado) e a terceira é a repetição. As três ficam
guardadas. Entre a validação e a oficial só mudou a leitura do pico de memória.
