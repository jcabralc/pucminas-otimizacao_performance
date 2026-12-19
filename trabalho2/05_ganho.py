"""Etapa 5: latência das variantes, só do modelo e fim a fim, em rodadas intercaladas."""
from comum import (ARQUIVOS, NOMES, THREADS, argumentos, artefato, caminho, carregar_torch, coleta,
                   comparar, conferir_energia, preparar, resumir, salvar_json, torch, tt)

args = argumentos("ganho medido")
conferir_energia()
b = preparar()


def fn_torch(chave):
    m = carregar_torch(chave)

    def f(x):
        with torch.no_grad():
            return int(m(torch.from_numpy(x)).argmax(1).item())
    return f


def fn_ort(chave):
    s = tt.sessao_onnx(artefato(chave), threads=THREADS)
    return lambda x: int(s.run(None, {"entrada": x})[0].argmax())


modelos = {c: (fn_ort if c.startswith("ort") else fn_torch)(c) for c in ARQUIVOS}


def servico(chave, pre=tt.preprocess_rapido):
    f = modelos[chave]

    def responder(texto):
        x = tt.np.asarray(pre(texto), dtype=tt.np.float32)[None]
        return f(x)
    return responder


def medir_grupo(titulo, variantes, entradas):
    print(f"\n== {titulo}")
    am = comparar(variantes, entradas, args.n, args.rodadas, args.aquecimento)
    return am, {c: resumir(c, a) for c, a in am.items()}


vetores = [x[None] for x in b.X_teste.numpy()]
# fp32_de_novo é o teste A/A: mostra a diferença que é só ruído
am_mod, r_mod = medir_grupo(
    "só o modelo", [(c, modelos[c]) for c in ARQUIVOS] + [("fp32_de_novo", modelos["fp32"])], vetores)

fim = [("baseline", b.responder_baseline),
       ("ort_int8_pre_lento", servico("ort_int8", tt.preprocess_lento))]
fim += [(c, servico(c)) for c in ARQUIVOS]
am_fim, r_fim = medir_grupo("fim a fim", fim, b.textos_teste)

am_pre, r_pre = medir_grupo("só o pré-processamento",
                            [("pre_lento", tt.preprocess_lento), ("pre_rapido", tt.preprocess_rapido)],
                            b.textos_teste)

# o cache de n-gramas já viu os textos de teste; quanto faltaria se só tivesse visto o treino?
def ngramas(textos):
    for t in textos:
        limpo = tt._limpar(t)
        for n in (3, 4, 5):
            for i in range(len(limpo) - n + 1):
                yield limpo[i:i + n]


vistos = set(ngramas(b.textos[:tt.N_TREINO]))
teste = list(ngramas(b.textos_teste))
falta = sum(g not in vistos for g in teste) / len(teste)
print(f"\nn-gramas do teste que não estavam no treino: {falta:.3%}")

coleta.salvar_amostras(caminho("amostras_modelo.csv"), am_mod)
coleta.salvar_amostras(caminho("amostras_fim_a_fim.csv"), am_fim)
coleta.salvar_amostras(caminho("amostras_pre.csv"), am_pre)
salvar_json("ganho.json", {"args": vars(args), "nomes": NOMES, "modelo": r_mod, "fim_a_fim": r_fim,
                           "pre": r_pre, "ngramas_fora_do_cache": falta})
