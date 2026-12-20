"""Pré-processamento da configuração final: o compilado do trabalho 3, agora também com acentos.

Na bancada, qualquer caractere fora de a-z, 0-9 e espaço vira espaço. Trocar cada
caractere não ASCII por "?" antes da limpeza dá o mesmo resultado.
"""
from comum import np
from pre_compilado import DIM, TABELA, _vetorizar, _vetorizar_lote


def _bytes(texto):
    return texto.encode() if texto.isascii() else texto.lower().encode("ascii", "replace")


def preprocess_final(texto, tabela=TABELA):
    saida = np.empty(DIM, dtype=np.float32)
    _vetorizar(np.frombuffer(_bytes(texto), dtype=np.uint8), saida, tabela)
    return saida


def preprocess_lote(textos):
    if len(textos) == 1:
        return preprocess_final(textos[0])[None]
    brutos = [_bytes(t) for t in textos]
    ini = np.cumsum([0] + [len(b) for b in brutos])
    saida = np.empty((len(textos), DIM), dtype=np.float32)
    _vetorizar_lote(np.frombuffer(b"".join(brutos), dtype=np.uint8), ini, saida, TABELA)
    return saida
