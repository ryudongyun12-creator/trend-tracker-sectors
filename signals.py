# -*- coding: utf-8 -*-
"""
돌파, 눌림, 이탈이 언제 있었는지 일봉으로 찾습니다. (유동윤의 "내 매수 패턴" 문서 기준)

- 돌파: 장중 고가가 선을 넘은 날. 종가를 기다리지 않음
- 눌림: 돌파한 바로 그 선까지 장중 저가가 다시 내려온 날
- 이탈: 돌파한 뒤 장중 저가가 선보다 3% 아래(주의), 5% 아래(이탈)로 내려간 날

문서에 숫자가 없어 여기서 정한 것은 아래 상수와 vcp()에 있습니다. 날마다 그날까지의 값만 써서 판단합니다.
"""
import json
import os
import shutil

import numpy as np

BASE_GAP = 10        # 박스·컵·신고점 선: 고점을 찍고 이만큼(거래일) 지난 뒤에 넘어야 함
BASE_LEFT = 20       # 그 고점은 앞선 20거래일 중 가장 높아야 함
BASE_DIP = 0.03      # 그 고점에서 넘기 전까지 3% 이상 내려온 적이 있어야 함
LOOKBACK = 250       # 이보다 오래된 고점은 보지 않음
WARN, STOP = 0.03, 0.05
TRACK = 65           # 돌파 뒤 눌림과 이탈을 따라가는 기간(문서에서 가장 늦은 눌림이 약 석 달 뒤)
CALM = 3             # 선 위에서 3거래일 이상 머문 뒤 다시 닿아야 새 눌림으로 셈
RETRY, RETRY_DAYS = 2, 40   # 이탈한 선을 다시 넘으면 40거래일 안에 두 번까지 돌파로 침
STEP = 0.02          # 이미 돌파한 상태면 2% 넘게 높은 선만 새 돌파로 침
DAYS = 252           # 차트에 담는 기간
SHARD = 20           # 차트 파일 하나에 담는 종목 수


def vcp(H, L, i):
    """최근 30거래일 안에서 하락 폭이 4분의 3 이하로 줄어든 두 수축을 찾아 (마지막 고점, 날짜 번호)를 돌려줌."""
    P = [p for p in range(max(3, i - 30), i - 1) if H[p] >= max(H[p - 2:p]) and H[p] >= max(H[p + 1:min(p + 3, i)])]
    if len(P) < 2:
        return None
    q = P[-1]
    if max(H[q + 1:i]) > H[q]:
        return None
    last = 1 - min(L[q + 1:i]) / H[q]
    if not 0.02 <= last <= 0.10:
        return None
    for p in P[-2::-1]:
        if H[p] < H[q] * 0.995:
            continue
        first = 1 - min(L[p:q]) / H[p]
        if H[q] >= H[p] * 0.92 and 0.05 <= first <= 0.35 and last <= first * 0.75:
            return H[q], q
        if H[p] > H[q]:
            break
    return None


def lines_broken(H, L, i):
    """i일에 처음 넘은 선 [(가격, 종류)]."""
    out, top = [], 0
    for p in range(i - 1, max(BASE_LEFT, i - LOOKBACK), -1):
        if H[p] <= top:
            continue
        top = H[p]                       # p 뒤로 이보다 높은 날이 없음 = 아직 넘지 못한 고점
        if top >= H[i]:
            break
        if i - p >= BASE_GAP and top >= max(H[p - BASE_LEFT:p]) and min(L[p:i]) <= top * (1 - BASE_DIP):
            out.append((top, "base"))
    v = vcp(H, L, i)
    if v and v[0] < H[i]:
        out.append((v[0], "vcp"))
    return out


def find(o, h, l, c, v):
    """사건 목록. brk 돌파, pull 눌림, warn 3% 아래, out 5% 아래. b는 돌파한 날, end는 그 선을 더 따라가지 않는 날."""
    O, H, L, C, V = (list(map(float, x)) for x in (o, h, l, c, v))
    ev, now, failed, tries = [], None, [], {}
    for i in range(30, len(C)):
        if now and i - now["i"] > TRACK:
            now["end"], now = i - 1, None
        if now:
            line, low = now["line"], L[i]
            e = {"i": i, "line": line, "b": now["i"], "low": low / line - 1}
            if low <= line * (1 - STOP):
                ev.append({**e, "k": "out"})
                failed.append((line, i))
                now["end"], now = i, None
            elif low <= line:
                if now["away"] >= CALM:
                    ev.append({**e, "k": "pull"})
                now["away"] = 0
                if low <= line * (1 - WARN) and not now["warned"]:
                    now["warned"] = True
                    ev.append({**e, "k": "warn"})
            else:
                now["away"] += 1

        ma50, ma200 = sum(C[max(0, i - 50):i]) / min(50, i), sum(C[max(0, i - 200):i]) / min(200, i)
        if C[i - 1] < ma200 or max(C[i - 1], O[i]) < ma50:      # 하락 추세 속 반등은 돌파로 보지 않음
            continue
        found = lines_broken(H, L, i)
        found += [(x, "re") for x, j in failed
                  if i - j <= RETRY_DAYS and C[i - 1] <= x < H[i] and tries.get(x, 0) < RETRY]
        if now:
            found = [f for f in found if f[0] > now["line"] * (1 + STEP)]
        if not found:
            continue
        line, kind = max(found)
        if now:
            now["end"] = i
        if kind == "re":
            tries[line] = tries.get(line, 0) + 1
        failed = [f for f in failed if f[0] > line]
        avg = sum(V[max(0, i - 50):i]) / min(50, i)
        now = {"i": i, "k": "brk", "line": line, "b": i, "kind": kind, "open": O[i] / line - 1, "close": C[i] / line - 1,
               "vol": V[i] / avg if avg else None, "end": len(C) - 1, "away": CALM, "warned": False}
        ev.append(now)
        if O[i] > line >= L[i]:          # 선 위에서 시작해 그날 선까지 내려온 경우
            ev.append({"i": i, "k": "pull", "line": line, "b": i, "low": L[i] / line - 1})
            now["away"] = 0
    return ev


def num(x, n=5):
    return None if x is None or not np.isfinite(x) else float(f"{float(x):.{n}g}")


def chart(d):
    """(차트 자료, 가장 최근 신호 [종류, 날짜, 며칠 전, 선]). d는 배당을 뺀 실제 주가(분할만 반영)의 일봉."""
    d = d.dropna(subset=["Open", "High", "Low", "Close"])
    c = d["Close"]
    ev, n = find(d["Open"], d["High"], d["Low"], c, d["Volume"].fillna(0)), len(d)
    s = max(0, n - DAYS)
    days = [x.strftime("%Y-%m-%d") for x in d.index]
    pct = lambda x: None if x is None else round(x * 100, 1)
    E = []
    for e in ev:
        if e["k"] == "brk":
            if e["end"] >= s:
                E.append([e["i"] - s, "brk", num(e["line"]), e["i"] - s, e["end"] - s, e["kind"], pct(e["open"]), pct(e["close"]),
                          None if e["vol"] is None else round(e["vol"], 1)])
        elif e["i"] >= s:
            E.append([e["i"] - s, e["k"], num(e["line"]), e["b"] - s, pct(e["low"])])
    col = lambda x: [num(y) for y in x.iloc[s:]]
    data = {"d": days[s:], "o": col(d["Open"]), "h": col(d["High"]), "l": col(d["Low"]), "c": col(c),
            "v": [int(x) for x in d["Volume"].fillna(0).iloc[s:] / 1000],
            "m50": col(c.rolling(50).mean()), "m200": col(c.rolling(200).mean()), "e": E}
    x = ev[-1] if ev else None
    return data, x and [x["k"], days[x["i"]], n - 1 - x["i"], num(x["line"])]


def save(charts, folder):
    """종목 20개씩 묶어 folder/0.json, 1.json …에 저장하고 {티커: 파일 번호}를 돌려줌. 날짜는 묶음마다 한 번만 적음."""
    shutil.rmtree(folder, ignore_errors=True)
    os.makedirs(folder)
    names, where = list(charts), {}
    for k in range(0, len(names), SHARD):
        part = {t: charts[t] for t in names[k:k + SHARD]}
        cal = max((x["d"] for x in part.values()), key=len)
        out = {t: {f: y for f, y in x.items() if f != "d" or y != cal[-len(y):]} for t, x in part.items()}
        with open(os.path.join(folder, f"{k // SHARD}.json"), "w", encoding="utf-8") as f:
            json.dump({"cal": cal, "s": out}, f, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        where.update({t: k // SHARD for t in part})
    return where
