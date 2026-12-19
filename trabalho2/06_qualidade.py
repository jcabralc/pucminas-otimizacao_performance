"""Etapa 6: qualidade de cada variante contra o fp32 do trabalho 1 e contrato completo."""
from comum import (ARQUIVOS, DIR_ARTEFATOS, NOMES, artefato, caminho, coleta, ler_json, mb, np, os,
                   preparar, salvar_json, tt)

b = preparar()
_, yv = b.verificacao()
arq = lambda nome: np.load(os.path.join(DIR_ARTEFATOS, nome))  # noqa: E731
z = {**arq("logits_torch.npz"), **arq("logits_ort.npz")}
ref = z["fp32"].argmax(1)
ganho = ler_json("ganho.json")["fim_a_fim"]


def avaliar(nome, pred):
    v = tt.veredito_qualidade(yv, ref, pred, nome=nome)
    v.update(f1_ref=tt.f1_macro(yv, ref), f1=tt.f1_macro(yv, pred),
             alteradas=int((pred != ref).sum()), por_classe=list(tt.f1_por_classe(yv, pred)))
    return v


saida = {"n": len(yv), "por_classe_ref": list(tt.f1_por_classe(yv, ref)),
         "variantes": {}, "ajuste_fino": {}, "contrato": {}}
for c in ARQUIVOS:
    if c == "fp32":
        continue
    pred = z[c].argmax(1)
    saida["variantes"][c] = avaliar(NOMES[c], pred)
    coleta.salvar_predicoes(caminho(f"predicoes_{c}.csv"), yv, ref, pred)

print("\n== poda 50% + 1 época de ajuste + int8, por semente")
for s, pred in arq("predicoes_ajuste.npz").items():
    saida["ajuste_fino"][s] = avaliar(s, pred)
    coleta.salvar_predicoes(caminho(f"predicoes_poda50_ajuste_{s}.csv"), yv, ref, pred)

print("\n== F1 por classe (P1 a P4)")
print(f"{'referência':<30}", np.round(saida["por_classe_ref"], 4))
for c, v in saida["variantes"].items():
    print(f"{NOMES[c]:<30}", np.round(v["por_classe"], 4))

for c in ARQUIVOS:
    g = ganho[c]
    queda = 0.0 if c == "fp32" else saida["variantes"][c]["ic_sup_pp"]
    print(f"\n== contrato: {NOMES[c]} + preprocess_rapido (queda no pior caso do IC)")
    ok = tt.avaliar_contrato(p95_ms=g["p95"], throughput=g["throughput_req_s"],
                             artefato_mb=mb(artefato(c)), queda_f1_pp=queda)
    saida["contrato"][c] = {"cumpre": ok, "custo_mensal_usd": tt.custo_mensal(g["throughput_req_s"]),
                            "replicas": tt.replicas_para(g["throughput_req_s"])}
salvar_json("qualidade.json", saida)
