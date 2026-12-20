"""Etapa 1: ficha de ambiente e tempo de cada parte, um chamado por vez."""
import time

from comum import (LAMBDA, MODELO_T2, UTILIZACAO_ALVO, caminho, carregar_modelo, coleta,
                   conferir_maquina, estatisticas, np, os, preparar, salvar_json, torch, tt)
from pre_compilado import DIM, TABELA, _vetorizar, preprocess_compilado

RODADAS, N = 5, 200
conferir_maquina()
b = preparar()
textos_verif = tt.gerar_tickets(tt.N_VERIFICACAO, tt.SEED + 1)[0]

iguais = all(np.array_equal(preprocess_compilado(t), tt.preprocess_rapido(t))
             for t in b.textos + textos_verif)
print(f"pré compilado igual ao da bancada em {len(b.textos + textos_verif)} textos: {iguais}")
if not iguais:
    raise SystemExit("o pré-processamento compilado mudou a saída")

modelo = carregar_modelo()


def prever(x, threads=2):
    torch.set_num_threads(threads)
    with torch.no_grad():
        return int(modelo(torch.from_numpy(x)).argmax(1))


def pre_sem_cache(texto):
    saida = np.empty(DIM, dtype=np.float32)
    _vetorizar(np.frombuffer(texto.encode(), dtype=np.uint8), saida, np.zeros_like(TABELA))


textos = b.textos_teste
vetores = [x[None] for x in b.X_teste.numpy()]
casos = {
    "pre_t2": (tt.preprocess_rapido, textos),
    "pre_compilado": (preprocess_compilado, textos),
    "pre_compilado_sem_cache": (pre_sem_cache, textos),
    "modelo_1t": (lambda x: prever(x, 1), vetores),
    "modelo_2t": (prever, vetores),
    "fim_a_fim_t2": (lambda t: prever(tt.preprocess_rapido(t)[None]), textos),
    "fim_a_fim_compilado": (lambda t: prever(preprocess_compilado(t)[None]), textos),
}
amostras = {c: [] for c in casos}
for r in range(RODADAS):
    for nome, (fn, entradas) in casos.items():
        amostras[nome] += tt.medir(fn, n=N, aquecimento=30, entradas=entradas[r * 20:])
coleta.salvar_amostras(caminho("amostras_partes.csv"), amostras)

partes = {}
for nome, a in amostras.items():
    e = partes[nome] = estatisticas(a)
    e["req_s"] = 1000 / e["media"]
    print(f"{nome:<26} p50 {e['p50']:.3f}  p95 {e['p95']:.3f}  CV {e['cv']:.0f}%  {e['req_s']:.0f} req/s")

# quem chega a 800 req/s com folga?
print(f"\ncapacidade mínima por réplica com a folga: {LAMBDA / UTILIZACAO_ALVO:.0f} req/s")
salvar_json("ponto_de_partida.json", {
    "partes": partes, "pre_identico": iguais, "textos_comparados": len(b.textos + textos_verif),
    "artefato_mb": os.path.getsize(MODELO_T2) / 1e6, "hora": time.strftime("%Y-%m-%d %H:%M")})
torch.set_num_threads(2)
ficha = coleta.ficha_ambiente(extras={"cpus_do_processo": sorted(os.sched_getaffinity(0))})
salvar_json("ficha_ambiente.json", ficha)
