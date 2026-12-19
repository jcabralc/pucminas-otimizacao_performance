"""Etapa 1: refaz o baseline do trabalho 1 com 2 threads e grava a nova ficha."""
from comum import (MODELO_REF, THREADS, argumentos, caminho, coleta, conferir_energia, mb, np,
                   os, preparar, resumir, salvar_json, sha256, tt)

args = argumentos("baseline com 2 threads")
conferir_energia()
cpus = sorted(os.sched_getaffinity(0))
b = preparar()
print("== ficha de ambiente")
ficha = coleta.ficha_ambiente(extras={"threads_ort": THREADS, "cpus_do_processo": cpus})

print("\n== baseline (responder_baseline)")
aquec = 10
am_var = tt.medir(b.responder_baseline, n=args.n, aquecimento=aquec, entradas=b.textos_teste)
r_var = resumir("baseline, chamados variados", am_var)
am_rep = tt.medir(lambda: b.responder_baseline(b.exemplo), n=args.n, aquecimento=aquec)
r_rep = resumir("baseline, chamado repetido", am_rep)
coleta.salvar_amostras(caminho("amostras_baseline.csv"),
                       {"baseline_variado": am_var, "baseline_repetido": am_rep})

Xv, yv = b.verificacao()
pred = tt.prever(b.modelo, Xv)
f1 = tt.f1_macro(yv, pred)
print(f"\nmacro-F1 de referência (verificação, {len(yv)} chamados): {f1:.4f}")
print(f"modelo do trabalho 1: {mb(MODELO_REF):.1f} MB, sha256 {sha256(MODELO_REF)[:16]}")

# o pré-processamento rápido tem de dar o mesmo vetor
iguais = all(np.allclose(tt.preprocess_lento(t), tt.preprocess_rapido(t), atol=1e-6)
             for t in b.textos_teste[:200])
print(f"preprocess_rapido igual ao lento em 200 chamados: {iguais}")

print()
tt.avaliar_contrato(p95_ms=r_var["p95"], throughput=r_var["throughput_req_s"],
                    artefato_mb=mb(MODELO_REF), queda_f1_pp=0.0)
salvar_json("ficha_ambiente.json", ficha)
salvar_json("baseline_resumo.json", {
    "aquecimento": aquec, "variado": r_var, "repetido": r_rep, "f1_verificacao": f1,
    "f1_por_classe": list(tt.f1_por_classe(yv, pred)), "artefato_mb": mb(MODELO_REF),
    "sha256_modelo": sha256(MODELO_REF), "rapido_igual_ao_lento": iguais})
