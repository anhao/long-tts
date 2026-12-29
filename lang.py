import re, numpy as np
from frontend import frontend, encode


def classify(mark):
    if "?" in mark or "？" in mark:
        return 2
    if "!" in mark or "！" in mark:
        return 3
    if "…" in mark:
        return 5
    if "。" in mark or "." in mark:
        return 1
    if mark:
        return 4
    return 1


def context(units, punct):
    # Assign each syllable its local phrase ending plus distances to its boundaries.
    a = np.zeros((len(units), 5), np.float32)
    s = 0
    for k in range(len(units)):
        if units[k] == "_" and k > 0 or k == len(units) - 1:
            end = k - int(units[k] == "_")
            j = np.arange(s, k + 1)
            a[j, 0] = punct[min(k, len(punct) - 1)]
            a[j, 1] = np.exp(-np.maximum(0, end - j) * 0.55)
            a[j, 2] = np.exp(-np.maximum(0, j - s) * 0.55)
            a[j, 3] = (j - s) / max(1, k - s)
            a[j, 4] = float(k == len(units) - 1)
            s = k + 1
    return a


styles = ["plain", "chat", "gentle", "query", "bright", "clear", "care", "alert"]


def tokenize(text, vocab, lex):
    toks = ["_"]
    ids = [0]
    marks = [1]
    idx = {k: i for i, k in enumerate(vocab)}
    for part, mark in re.findall("([一-鿿]+)([^一-鿿]*)", text):
        seq = frontend(part)[1:-1]
        assert len(seq) == len(part)
        toks.extend(seq + ["_"])
        marks.extend([0] * len(seq) + [classify(mark)])
        ids.extend([lex.get(c, 0) for c in part] + [0])
    i, t = encode(toks, idx)
    return np.array(i), np.array(t), context(toks, marks), np.array(ids)
