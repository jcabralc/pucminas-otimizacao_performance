"""Etapa 3: conferir o resultado da etapa 2 por outro método.

1) remover o pré-processamento (vetor já pronto): Amdahl prevê T*(1-p)
2) trocar por versões com a mesma saída: preprocess_rapido no lugar do
   lento, e eval + no_grad no modelo. Amdahl prevê T*((1-p) + p/s)
3) profilers por amostragem: um amostrador por SIGALRM (só Linux) e o
   py-spy, se estiver instalado

    python 03_verificacao.py --threads 4
"""
import collections
import json
import os
import shutil
import signal
import subprocess
import sys
import time

import numpy as np
import torch

from comum import (AQUI, amdahl, argumentos, caminho, coleta, comparar, p50,
                   preparar, salvar_json, tt)

args = argumentos("verificação",
                  rodadas={"type": int, "default": 5})
b = preparar(args.threads)
n_rodada = max(1, args.n // args.rodadas)
n_dist = min(len(b.textos_teste), args.rodadas * (n_rodada + args.aquecimento))
textos = b.textos_teste[:n_dist]
indices = list(range(n_dist))

# as versões trocadas precisam dar a mesma saída
iguais = all(np.allclose(np.asarray(tt.preprocess_lento(t), dtype=np.float32),
                         tt.preprocess_rapido(t), atol=1e-6) for t in textos[:50])
print(f"preprocess_rapido == preprocess_lento em 50 chamados (atol=1e-6): {iguais}")
vets = [tt.preprocess_lento(t) for t in textos]


def modelo_treino(x):
    b.modelo.train()
    return int(b.modelo(x).argmax(1).item())


def modelo_inferencia(x):
    b.modelo.eval()
    with torch.no_grad():
        return int(b.modelo(x).argmax(1).item())


pred_iguais = all(modelo_treino(torch.tensor([v], dtype=torch.float32)) ==
                  modelo_inferencia(torch.tensor([v], dtype=torch.float32))
                  for v in vets[:50])
print(f"modelo em eval+no_grad prevê o mesmo que em modo treino (50 chamados): {pred_iguais}")

# 1 e 2: remover / substituir
VARIANTES = [
    ("baseline", lambda k: b.responder_baseline(textos[k])),
    ("só preprocess_lento", lambda k: tt.preprocess_lento(textos[k])),
    ("só preprocess_rapido", lambda k: tt.preprocess_rapido(textos[k])),
    ("só modelo (treino)", lambda k: modelo_treino(torch.tensor([vets[k]], dtype=torch.float32))),
    ("só modelo (eval+no_grad)", lambda k: modelo_inferencia(torch.tensor([vets[k]], dtype=torch.float32))),
    ("REMOVIDO pré-proc. (vetor pronto)",
     lambda k: modelo_treino(torch.tensor([vets[k]], dtype=torch.float32))),
    ("SUBST. pré-proc. -> rápido",
     lambda k: modelo_treino(torch.tensor([tt.preprocess_rapido(textos[k]).tolist()],
                                          dtype=torch.float32))),
    ("SUBST. modelo -> eval+no_grad",
     lambda k: modelo_inferencia(torch.tensor([tt.preprocess_lento(textos[k])],
                                              dtype=torch.float32))),
]
print("\nmedindo (intercalado, chamados variados)...")
acc = comparar(VARIANTES, rodadas=args.rodadas, n=n_rodada,
               aquecimento=args.aquecimento, entradas=indices)
res = {nome: tt.resumo(nome, acc[nome], largura=36) for nome, _ in VARIANTES}
coleta.salvar_amostras(caminho("amostras_verificacao.csv"), acc)

T = res["baseline"]["p50"]
s_pre = res["só preprocess_lento"]["p50"] / res["só preprocess_rapido"]["p50"]
s_mod = res["só modelo (treino)"]["p50"] / res["só modelo (eval+no_grad)"]["p50"]
# usa as frações da etapa 2; se ela não rodou, as medianas daqui
try:
    with open(caminho("componentes_amdahl.json"), encoding="utf-8") as f:
        fr = {l["componente"]: l["fracao"] for l in json.load(f)["tabela"]}
    p_pre = fr["pré-processamento (preprocess_lento)"]
    p_mod = fr["modelo (modo treino, com grafo)"]
    origem_p = "etapa 2 (cronômetro dentro do serviço)"
except (FileNotFoundError, KeyError):
    p_pre = res["só preprocess_lento"]["p50"] / T
    p_mod = res["só modelo (treino)"]["p50"] / T
    origem_p = "medianas isoladas desta execução"
print(f"\nfrações testadas (origem: {origem_p}): pré-processamento {p_pre:.1%}, modelo {p_mod:.1%}")

previsoes = [
    ("REMOVIDO pré-proc. (vetor pronto)", T * (1 - p_pre),
     f"T·(1-p), p_pre={p_pre:.1%}"),
    ("SUBST. pré-proc. -> rápido", T / amdahl(p_pre, s_pre),
     f"Amdahl com p_pre={p_pre:.1%}, s={s_pre:.1f}x"),
    ("SUBST. modelo -> eval+no_grad", T / amdahl(p_mod, s_mod),
     f"Amdahl com p_mod={p_mod:.1%}, s={s_mod:.2f}x"),
]
print(f"\n{'experimento':<36} {'previsto':>9} {'medido':>9} {'erro':>7}  base da previsão")
print("-" * 100)
tabela = []
for nome, prev, base in previsoes:
    med = res[nome]["p50"]
    erro = (med - prev) / prev
    tabela.append({"experimento": nome, "previsto_ms": prev, "medido_ms": med,
                   "erro_rel": erro, "base": base,
                   "ganho_medido_x": T / med, "teto_amdahl_x": None})
    print(f"{nome:<36} {prev:>8.2f}  {med:>8.2f}  {erro:>+6.1%}  {base}")
print(f"\nganho observado ao remover o pré-processamento: {T / res['REMOVIDO pré-proc. (vetor pronto)']['p50']:.2f}x "
      f"(teto de Amdahl previsto: {amdahl(p_pre):.2f}x)")

# Interferência: o modelo fica mais lento logo depois do pré-processamento?
# (na validação, remover o pré-processamento rendeu um pouco mais que o teto.)
# Hipóteses: threads do PyTorch "dormindo" ou cache suja. Mede o modelo depois
# de nada, de um sleep, de um laço ocupado e do preprocess_lento.
print("\ninterferência: tempo só do modelo, conforme o que roda antes")
x0 = torch.tensor([vets[0]], dtype=torch.float32)
dur_pre = res["só preprocess_lento"]["p50"] / 1000


def ocupar(seg):
    fim = time.perf_counter() + seg
    while time.perf_counter() < fim:
        pass


ANTES = [("nada (modelo em sequência)", lambda k: None),
         ("time.sleep (CPU ociosa)", lambda k: time.sleep(dur_pre)),
         ("laço Python ocupado, sem alocar", lambda k: ocupar(dur_pre)),
         ("preprocess_lento", lambda k: tt.preprocess_lento(textos[k]))]
interf = {nome: [] for nome, _ in ANTES}
for r in range(args.rodadas):
    for nome, antes in ANTES:
        for i in range(n_rodada + args.aquecimento):
            k = (r * n_rodada + i) % len(textos)
            antes(k)
            t0 = time.perf_counter()
            modelo_treino(x0)
            dt = (time.perf_counter() - t0) * 1000
            if i >= args.aquecimento:
                interf[nome].append(dt)
res_interf = {nome: tt.resumo(f"modelo após {nome}", a, largura=48) for nome, a in interf.items()}
coleta.salvar_amostras(caminho("amostras_interferencia.csv"), interf)

# 3: profilers por amostragem
amostragem = {}
if shutil.which("py-spy"):
    print("\npy-spy encontrado: amostrando o serviço de fora do processo...")
    bruto = caminho("pyspy_raw.txt")
    # --idle porque sem ele o py-spy descarta as amostras em que a thread
    # principal espera as threads do OpenMP, e o modelo sai subcontado
    cmd = ["py-spy", "record", "--idle", "--rate", "500", "--format", "raw", "-o", bruto, "--",
           sys.executable, os.path.join(AQUI, "servico_loop.py"), "8", str(args.threads)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode == 0 and os.path.exists(bruto):
        subprocess.run(["py-spy", "record", "--idle", "--rate", "500", "-o", caminho("pyspy.svg"), "--",
                        sys.executable, os.path.join(AQUI, "servico_loop.py"), "8",
                        str(args.threads)], capture_output=True)
        cont = collections.Counter()
        linhas = collections.Counter()
        for linha in open(bruto, encoding="utf-8"):
            pilha, _, n = linha.rstrip().rpartition(" ")
            if "responder_baseline" not in pilha:
                continue
            n = int(n)
            if "preprocess_lento" in pilha:
                cont["pré-processamento"] += n
                folha = pilha.split(";")[-1]
                linhas[folha] += n
            elif "torch" in pilha or "forward" in pilha:
                cont["modelo/torch"] += n
            else:
                cont["outros (conversão, argmax...)"] += n
        tot = sum(cont.values()) or 1
        print(f"{'componente (py-spy)':<36} {'amostras':>9} {'fração':>8}")
        for k, v in cont.most_common():
            print(f"{k:<36} {v:>9} {v / tot:>8.1%}")
        print("\nlinhas mais amostradas dentro do pré-processamento:")
        for k, v in linhas.most_common(5):
            print(f"  {v / tot:6.1%}  {k}")
        amostragem = {"ferramenta": "py-spy 500 Hz (--idle)", "fracoes": {k: v / tot for k, v in cont.items()},
                      "linhas_pre": {k: v / tot for k, v in linhas.most_common(10)}}
    else:
        print("py-spy falhou:", r.stderr[-500:])

pyspy = amostragem
amostragem = {}
if hasattr(signal, "SIGALRM") and hasattr(signal, "setitimer"):
    print("\nAmostrador de relógio de parede (SIGALRM, 1 ms, ponderado pelo tempo):")

    class Amostrador:
        # Baseado no da aula 2, mas com ITIMER_REAL (tempo de parede).
        # O sinal só é tratado entre bytecodes, então durante a matmul em C a
        # amostra atrasa; por isso cada amostra vale o tempo desde a anterior.

        def __init__(self, intervalo=0.001):
            self.intervalo = intervalo
            self.comp = collections.Counter()
            self.linhas = collections.Counter()
            self.ultimo = None

        def _tique(self, _sig, frame):
            agora = time.perf_counter()
            dt = agora - self.ultimo
            self.ultimo = agora
            pilha, f = [], frame
            while f is not None:
                pilha.append((f.f_code.co_name, f.f_code.co_filename, f.f_lineno))
                f = f.f_back
            nomes = [p[0] for p in pilha]
            if "responder_baseline" not in nomes:
                return
            if "preprocess_lento" in nomes:
                self.comp["pré-processamento"] += dt
                folha = pilha[0]
                self.linhas[f"{folha[0]}:{folha[2]}"] += dt
            elif any("torch" in p[1] for p in pilha):
                self.comp["modelo/torch"] += dt
            else:
                self.comp["outros (conversão, argmax...)"] += dt

        def __enter__(self):
            self.ultimo = time.perf_counter()
            self._ant = signal.signal(signal.SIGALRM, self._tique)
            signal.setitimer(signal.ITIMER_REAL, self.intervalo, self.intervalo)
            return self

        def __exit__(self, *exc):
            signal.setitimer(signal.ITIMER_REAL, 0, 0)
            signal.signal(signal.SIGALRM, self._ant)

    with Amostrador() as am:
        for t in textos:
            b.responder_baseline(t)
    tot = sum(am.comp.values()) or 1
    for k, v in am.comp.most_common():
        print(f"  {k:<36} {v:6.2f} s  {v / tot:6.1%}")
    print("  linhas mais amostradas no pré-processamento:")
    import inspect
    fonte, ini = inspect.getsourcelines(tt.preprocess_lento)
    for k, v in am.linhas.most_common(5):
        nome, ln = k.rsplit(":", 1)
        trecho = fonte[int(ln) - ini].strip() if nome == "preprocess_lento" else ""
        print(f"    {v / tot:6.1%}  {k:<24} {trecho[:70]}")
    amostragem = {"ferramenta": "amostrador SIGALRM 1 ms (ponderado)",
                  "fracoes": {k: v / tot for k, v in am.comp.items()},
                  "linhas_pre": {k: v / tot for k, v in am.linhas.most_common(10)}}
elif not pyspy:
    print("\nSem py-spy e sem SIGALRM (Windows): instale o py-spy (pip install py-spy)"
          " ou rode no WSL/Colab para ter o segundo profiler.")
amostragem = amostragem or pyspy     # uso o amostrador interno como principal

for nome_am, am_res in (("amostrador interno", amostragem if amostragem is not pyspy else {}),
                        ("py-spy", pyspy)):
    if am_res:
        f_pre = am_res["fracoes"].get("pré-processamento", 0)
        print(f"\nfração do pré-processamento: cronômetro {p_pre:.1%} x {nome_am} {f_pre:.1%}"
              f" -> diferença de {abs(f_pre - p_pre) * 100:.1f} p.p.")

salvar_json("verificacao.json", {
    "args": vars(args), "saida_identica_rapido": bool(iguais),
    "pred_identica_eval": bool(pred_iguais), "resumos": res,
    "p_pre": p_pre, "s_pre": s_pre, "p_mod": p_mod, "s_mod": s_mod, "origem_p": origem_p,
    "interferencia": res_interf,
    "tabela": tabela, "amostragem": amostragem, "pyspy": pyspy,
})
