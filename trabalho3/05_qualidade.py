"""Etapa 5: o lote muda alguma predição? E a configuração final cabe no orçamento?"""
import itertools
import os
import threading

from comum import caminho, carregar_modelo, coleta, np, preparar, salvar_json, torch, tt
from pre_compilado import preprocess_compilado
from replica import Replica

b = preparar()
textos, y = tt.gerar_tickets(tt.N_VERIFICACAO, tt.SEED + 1)
y = np.array(y)
X = torch.from_numpy(np.stack([preprocess_compilado(t) for t in textos]))
ref = tt.prever(b.modelo.eval(), X)
modelo = carregar_modelo()


def em_lotes(k):
    with torch.no_grad():
        return np.concatenate([modelo(X[i:i + k]).argmax(1).numpy() for i in range(0, len(X), k)])


def pelo_servico(clientes):
    """Passa os 4.000 chamados pelo serviço de verdade, com vários clientes ao mesmo tempo."""
    pred, fila = np.empty(len(textos), dtype=int), itertools.count()

    def cliente():
        while (i := next(fila)) < len(textos):
            pred[i] = r.pedir(textos[i])
    r.registros.clear()
    ts = [threading.Thread(target=cliente) for _ in range(clientes)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    return pred, float(np.mean([k for k, _ in r.registros]))


lote1 = em_lotes(1)
saida = {"n": len(y), "f1_ref": tt.f1_macro(y, ref), "contra_lote1": {}, "contra_ref": {}}
print("predições diferentes do lote 1:")
for k in (2, 3, 4, 5, 6, 7, 8, 32, 256):
    p = em_lotes(k)
    saida["contra_lote1"][k] = {"alteradas": int((p != lote1).sum()),
                                **tt.veredito_qualidade(y, lote1, p, nome=f"lote {k}")}

casos = {"lote_1": lote1, "lote_8": em_lotes(8)}
os.sched_setaffinity(0, {4, 5, 6, 7})
with Replica("microlote") as r:
    for clientes in (2, 16):
        casos[f"servico_{clientes}_clientes"], lm = pelo_servico(clientes)
        saida[f"lote_medio_{clientes}_clientes"] = lm
print("\ncontra o fp32 do trabalho 1:")
for nome, p in casos.items():
    saida["contra_ref"][nome] = {
        "alteradas": int((p != ref).sum()), "alteradas_lote1": int((p != lote1).sum()),
        "f1": tt.f1_macro(y, p), **tt.veredito_qualidade(y, ref, p, nome=nome)}
    print(f"  {saida['contra_ref'][nome]['alteradas']} de {len(y)} predições alteradas")
    coleta.salvar_predicoes(caminho(f"predicoes_{nome}.csv"), y, ref, p)
salvar_json("qualidade.json", saida)
