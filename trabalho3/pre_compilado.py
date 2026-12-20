"""Pré-processamento compilado com Numba, com a mesma saída do preprocess_rapido.

O md5 continua o mesmo, então o modelo não precisa ser treinado de novo. Os
n-gramas já vistos ficam em uma tabela de tamanho fixo; os outros têm o md5
calculado na hora, também em código compilado.
"""
import math

import numpy as np
from numba import njit, prange

import tartaruga as tt

DIM = tt.HASH_DIM
BITS = 16
TABELA = np.zeros(1 << BITS, dtype=np.uint64)  # chave << 12 | balde, em uma palavra só

# código de cada byte: 0 = espaço, 1 a 26 = letras, 27 a 36 = dígitos
_COD = np.zeros(128, dtype=np.uint8)
for _i in range(26):
    _COD[97 + _i] = _COD[65 + _i] = 1 + _i
for _i in range(10):
    _COD[48 + _i] = 27 + _i
_ASCII = np.frombuffer(b" abcdefghijklmnopqrstuvwxyz0123456789", dtype=np.uint8).copy()


def _empacotar(palavra):
    v = 0
    for c in palavra.encode():
        v = v << 6 | int(_COD[c])
    return v


_STOP = np.array(sorted(_empacotar(p) for p in set(tt.STOPWORDS)), dtype=np.uint64)
assert max(map(len, tt.STOPWORDS)) <= 10
_K = np.array([int(abs(math.sin(i + 1)) * 2 ** 32) & 0xFFFFFFFF for i in range(64)], dtype=np.uint32)
_R = np.array([7, 12, 17, 22] * 4 + [5, 9, 14, 20] * 4 + [4, 11, 16, 23] * 4 + [6, 10, 15, 21] * 4,
              dtype=np.uint32)


@njit(cache=True)
def _balde_md5(cod, i, n):
    """int(md5(n-grama), 16) % 4096, para n-gramas de até 5 caracteres."""
    m = np.zeros(16, dtype=np.uint32)
    for j in range(n + 1):
        byte = np.uint32(_ASCII[cod[i + j]]) if j < n else np.uint32(0x80)
        m[j >> 2] |= np.uint32(byte << np.uint32(8 * (j & 3)))
    m[14] = np.uint32(8 * n)
    a, b = np.uint32(0x67452301), np.uint32(0xEFCDAB89)
    c, d = np.uint32(0x98BADCFE), np.uint32(0x10325476)
    for k in range(64):
        if k < 16:
            f, g = (b & c) | (~b & d), k
        elif k < 32:
            f, g = (d & b) | (~d & c), (5 * k + 1) & 15
        elif k < 48:
            f, g = b ^ c ^ d, (3 * k + 5) & 15
        else:
            f, g = c ^ (b | ~d), (7 * k) & 15
        f = np.uint32(np.uint32(f) + a + _K[k] + m[g])
        a, d, c = d, c, b
        b = np.uint32(b + np.uint32((f << _R[k]) | (f >> np.uint32(np.uint32(32) - _R[k]))))
    d = np.uint32(d + np.uint32(0x10325476))
    return ((d >> np.uint32(16)) & np.uint32(0x0F)) << np.uint32(8) | (d >> np.uint32(24))


@njit(cache=True)
def _limpar(b, cod):
    """Minúsculas, símbolos viram espaço, espaços repetidos e stopwords saem."""
    fim, i, total = 0, 0, len(b)
    while i < total:
        while i < total and _COD[b[i]] == 0:
            i += 1
        if i == total:
            break
        ini = fim
        if fim > 0:
            cod[fim] = 0
            fim += 1
        p, v = fim, np.uint64(0)
        while i < total and _COD[b[i]] != 0:
            c = _COD[b[i]]
            cod[fim] = c
            v = (v << np.uint64(6)) | np.uint64(c)
            fim += 1
            i += 1
        if fim - p <= 10:
            k = np.searchsorted(_STOP, v)
            if k < len(_STOP) and _STOP[k] == v:
                fim = ini
    return fim


@njit(cache=True)
def _vetorizar(b, saida, tabela):
    cod = np.empty(len(b) + 1, dtype=np.uint8)
    fim = _limpar(b, cod)
    cont = np.zeros(DIM, dtype=np.int64)
    for n in (3, 4, 5):
        mascara = np.uint64((1 << (6 * n)) - 1)
        marca = np.uint64(n - 2) << np.uint64(30)
        v = np.uint64(0)
        for i in range(fim):
            v = ((v << np.uint64(6)) | np.uint64(cod[i])) & mascara
            if i < n - 1:
                continue
            chave = marca | v
            pos = (chave * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(64 - BITS)
            item = tabela[pos]
            if (item >> np.uint64(12)) != chave:
                item = (chave << np.uint64(12)) | np.uint64(_balde_md5(cod, i - n + 1, n))
                tabela[pos] = item
            cont[item & np.uint64(0xFFF)] += 1
    soma = 0
    for j in range(DIM):
        soma += cont[j] * cont[j]
    norma = math.sqrt(soma) if soma > 0 else 1.0
    for j in range(DIM):
        saida[j] = cont[j] / norma


@njit(cache=True, parallel=True)
def _vetorizar_lote(b, ini, saida, tabela):
    for k in prange(len(ini) - 1):
        _vetorizar(b[ini[k]:ini[k + 1]], saida[k], tabela)


def preprocess_compilado(texto):
    if not texto.isascii():  # caso raro: usa a versão da bancada
        return tt.preprocess_rapido(texto)
    saida = np.empty(DIM, dtype=np.float32)
    _vetorizar(np.frombuffer(texto.encode(), dtype=np.uint8), saida, TABELA)
    return saida


def preprocess_lote(textos):
    """Vários chamados de uma vez, divididos entre as threads do Numba."""
    if len(textos) == 1 or not all(t.isascii() for t in textos):
        return np.stack([preprocess_compilado(t) for t in textos])
    brutos = [t.encode() for t in textos]
    ini = np.cumsum([0] + [len(b) for b in brutos])
    saida = np.empty((len(textos), DIM), dtype=np.float32)
    _vetorizar_lote(np.frombuffer(b"".join(brutos), dtype=np.uint8), ini, saida, TABELA)
    return saida
