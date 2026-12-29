"""Mandarin pilot. Explicit pinyin input uses @ni2 hao3 ."""

import re
from pypinyin import lazy_pinyin, Style, load_phrases_dict

load_phrases_dict(
    {
        k: [[x] for x in v.split()]
        for k, v in {
            "银行": "yín háng",
            "行李": "xíng li",
            "重庆": "chóng qìng",
            "重来": "chóng lái",
            "便宜": "pián yi",
            "还钱": "huán qián",
            "音乐": "yīn yuè",
            "长大": "zhǎng dà",
            "重新": "chóng xīn",
            "行程": "xíng chéng",
            "还要": "hái yào",
        }.items()
    }
)
DIG = "零一二三四五六七八九"


def digits(s):
    return "".join(DIG[int(c)] for c in s)


def number(s):
    if len(s) > 4 or s.startswith("0"):
        return digits(s)
    out = ""
    for i, c in enumerate(s):
        if c != "0":
            if i and s[i - 1] == "0":
                out += "零"
            out += DIG[int(c)] + "个十百千"[len(s) - 1 - i].replace("个", "")
    return re.sub("^一十", "十", out)


def normalize(s):
    def clock(m):
        h, n = m.groups()
        return (
            number(str(int(h)))
            + "点"
            + (
                digits(n) + "分"
                if n.startswith("0") and n != "00"
                else (number(n) + "分" if n != "00" else "整")
            )
        )

    s = re.sub(r"([0-9]{1,2})[:：]([0-9]{2})", clock, s)
    s = re.sub(r"[0-9]{4}(?=年)|[0-9]+(?=号房|号线|房间)", lambda m: digits(m[0]), s)
    s = re.sub(r"([0-9]+)\.([0-9]+)", lambda m: number(m[1]) + "点" + digits(m[2]), s)
    return re.sub("[0-9]+", lambda m: number(m[0]), s)


def frontend(s):
    if s.startswith("@"):
        tokens = s[1:].split()
        if not tokens:
            raise ValueError("缺少拼音")
        return ["_"] + tokens + ["_"]
    out = ["_"]
    for phrase in re.split(r"[，。！？、；：,.!?…\s]+", normalize(s)):
        if not phrase:
            continue
        if not re.fullmatch(r"[\u4e00-\u9fff]+", phrase):
            raise ValueError("请用汉字或 @数字声调拼音输入，暂不支持 " + phrase)
        p = lazy_pinyin(phrase, style=Style.TONE3, neutral_tone_with_five=True)
        for i in range(len(p) - 1):
            if phrase[i] == "不" and p[i + 1].endswith("4"):
                p[i] = "bu2"
            if (
                phrase[i] == "一"
                and (i == 0 or phrase[i - 1] != "第")
                and not any(c in DIG for c in phrase[i + 1 : i + 2])
            ):
                p[i] = "yi2" if p[i + 1][-1] == "4" else "yi4"
            if p[i].endswith("3") and p[i + 1].endswith("3"):
                p[i] = p[i][:-1] + "2"
        out.extend(p + ["_"])
    if len(out) < 3:
        raise ValueError("请输入中文")
    return out


def encode(tokens, vocab):
    ids = []
    tones = []
    for t in tokens:
        if t == "_":
            ids.append(1)
            tones.append(0)
            continue
        # pypinyin spells 嗯 as syllabic n. The Mandarin pilot only has en.
        if re.fullmatch("n[1-5]", t) and "n" not in vocab and "en" in vocab:
            t = "e" + t
        if t[:-1] not in vocab:
            raise ValueError("音节未收录 " + t)
        ids.append(vocab[t[:-1]])
        tones.append(int(t[-1]))
    return ids, tones
