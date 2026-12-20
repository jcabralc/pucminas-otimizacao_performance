"""Etapa 7: cada lote que o microlote pode formar (1 a 8) contra o fp32 do trabalho 1."""
import csv

from comum import caminho, carregar_modelo, np, preparar, salvar_json, torch, tt
from pre_compilado import preprocess_compilado

b = preparar()
textos, y = tt.gerar_tickets(tt.N_VERIFICACAO, tt.SEED + 1)
y = np.array(y)
X = torch.from_numpy(np.stack([preprocess_compilado(t) for t in textos]))
ref = tt.prever(b.modelo.eval(), X)
modelo = carregar_modelo()
saida, preds = {}, []
for k in range(1, 9):
    with torch.no_grad():
        p = np.concatenate([modelo(X[i:i + k]).argmax(1).numpy() for i in range(0, len(X), k)])
    preds.append(p)
    saida[k] = {"alteradas": int((p != ref).sum()), "alteradas_lote1": int((p != preds[0]).sum()),
                "f1": tt.f1_macro(y, p), **tt.veredito_qualidade(y, ref, p, nome=f"lote {k}")}
with open(caminho("predicoes_por_lote.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["y", "referencia"] + [f"lote_{k}" for k in range(1, 9)])
    w.writerows(np.column_stack([y, ref] + preds).tolist())
salvar_json("qualidade_por_lote.json", {
    "f1_ref": tt.f1_macro(y, ref), "lotes": saida,
    "pior_caso_pp": max(v["ic_sup_pp"] for v in saida.values())})
