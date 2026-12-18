#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AI 金融儀表板產生器（銘傳大學「與 Python 金融計算」期末報告）

流程：
1. 從 Yahoo Finance 抓取台股＋美股共 21 檔標的2024 年起日線 OHLCV（真實資料）。
   - 若環境有安裝 yfinance 會優先使用；沒有時改用 requests 直接呼叫
     Yahoo Finance chart API，兩者資料源相同（皆為 Yahoo Finance）。
2. 計算技術指標（MA / RSI / MACD）與報酬風險統計
   （累積報酬、年化報酬、年化波動、Sharpe、最大回撤、Beta、勝率）。
3. 以手寫梯度下降訓練邏輯迴歸，預測隔日漲跌方向（時間切分 train/test）。
4. 輸出 data.json（快照）並把資料內嵌進 index.html，
   index.html 用瀏覽器直接開啟即可觀看；即時 API 失敗時顯示快照提示。

執行：python3 build_dashboard.py
相依：requests、numpy（yfinance 為選用）
"""

import json
import math
import os
from datetime import datetime, timedelta, timezone

import numpy as np
import requests

# ============================================================
# 設定區（呼應老師範本：改這裡即可換主標的）
# ============================================================
STUDENT_ID = "14541030"
STUDENT_NAME = "林坤翬"
TICKER = "NVDA"            # 預設主標的
BENCHMARK = "SPY"          # 預設基準（美股用 SPY、台股用 0050）
RISK_FREE_RATE = 0.02      # Sharpe 無風險利率假設：年化 2%（頁面有標示）
START = "2024-01-01"       # 對齊老師範本的資料起日
END = None                 # None = 抓到最新可得交易日（範本預設 2026-12-01）
TRADING_DAYS = 252         # 一年交易日假設

# 股票宇宙：(代號, 中文名, 市場, 族群, 基準代號, 是否為基準本身)
# 台股在 Yahoo Finance 需加 .TW 後綴，程式會自動處理。
UNIVERSE = [
    # ---- 美股 ----
    ("NVDA", "輝達", "US", "AI 晶片", "SPY", False),
    ("AAPL", "蘋果", "US", "大型科技", "SPY", False),
    ("MSFT", "微軟", "US", "大型科技", "SPY", False),
    ("GOOGL", "Alphabet", "US", "大型科技", "SPY", False),
    ("AMZN", "亞馬遜", "US", "大型科技", "SPY", False),
    ("META", "Meta", "US", "大型科技", "SPY", False),
    ("TSLA", "特斯拉", "US", "電動車與硬體", "SPY", False),
    ("AMD", "超微", "US", "AI 晶片", "SPY", False),
    ("AVGO", "博通", "US", "AI 晶片", "SPY", False),
    ("TSM", "台積電 ADR", "US", "AI 晶片", "SPY", False),
    ("SPY", "S&P 500 ETF", "US", "ETF 基準", "SPY", True),
    ("QQQ", "那斯達克100 ETF", "US", "ETF 基準", "SPY", True),
    # ---- 台股 ----
    ("2330", "台積電", "TW", "AI 晶片", "0050", False),
    ("2317", "鴻海", "TW", "電動車與硬體", "0050", False),
    ("2454", "聯發科", "TW", "AI 晶片", "0050", False),
    ("2308", "台達電", "TW", "電動車與硬體", "0050", False),
    ("2382", "廣達", "TW", "電動車與硬體", "0050", False),
    ("2412", "中華電", "TW", "電信", "0050", False),
    ("2881", "富邦金", "TW", "金融", "0050", False),
    ("2882", "國泰金", "TW", "金融", "0050", False),
    ("0050", "元大台灣50", "TW", "ETF 基準", "0050", True),
]

# 相關性熱力圖代表股（10 檔）
CORRELATION_SYMBOLS = ["NVDA", "AAPL", "MSFT", "TSLA", "AMD",
                       "TSM", "2330", "2317", "2454", "0050"]

HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; FinScopeDashboard/1.0)"}


# ============================================================
# 資料抓取
# ============================================================
def yahoo_symbol(symbol, market):
    """台股代號轉 Yahoo Finance 格式：2330 -> 2330.TW。"""
    return symbol + ".TW" if market == "TW" else symbol


def fetch_with_yfinance(symbol, market):
    """優先路徑：用 yfinance 抓日線。回傳 dict 或 None。"""
    try:
        import yfinance as yf
    except ImportError:
        return None
    try:
        hist = yf.Ticker(yahoo_symbol(symbol, market)).history(
            start=START, end=END, interval="1d", auto_adjust=False)
        if hist is None or len(hist) < 60:
            return None
        rows = []
        for ts, row in hist.iterrows():
            if any(math.isnan(float(row[c])) for c in
                   ["Open", "High", "Low", "Close"]):
                continue
            rows.append((ts.strftime("%Y-%m-%d"), float(row["Open"]),
                         float(row["High"]), float(row["Low"]),
                         float(row["Close"]), int(row["Volume"] or 0),
                         float(row["Adj Close"])))
        return rows or None
    except Exception as exc:  # yfinance 失敗就走 fallback
        print(f"  yfinance 抓 {symbol} 失敗（{exc}），改用 chart API")
        return None


def fetch_with_chart_api(symbol, market):
    """Fallback：requests 直呼 Yahoo Finance chart API（同一資料源）。"""
    url = ("https://query1.finance.yahoo.com/v8/finance/chart/"
           + yahoo_symbol(symbol, market))
    start_ts = int(datetime.fromisoformat(START).replace(
        tzinfo=timezone.utc).timestamp())
    end_ts = int(datetime.now(timezone.utc).timestamp()) + 86400
    resp = requests.get(url, params={"period1": start_ts, "period2": end_ts,
                                     "interval": "1d",
                                     "events": "div,splits"},
                        headers=HEADERS, timeout=30)
    resp.raise_for_status()
    result = resp.json()["chart"]["result"][0]
    stamps = result["timestamp"]
    quote = result["indicators"]["quote"][0]
    adjclose = (result["indicators"].get("adjclose", [{}])[0]
                .get("adjclose") or quote["close"])
    rows = []
    for i, ts in enumerate(stamps):
        o, h, l, c = (quote["open"][i], quote["high"][i],
                       quote["low"][i], quote["close"][i])
        if None in (o, h, l, c):
            continue
        date = datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d")
        vol = quote["volume"][i] or 0
        adj = adjclose[i] if adjclose[i] is not None else c
        rows.append((date, float(o), float(h), float(l), float(c), int(vol),
                     float(adj)))
    return rows


def fetch_stock(symbol, market):
    rows = fetch_with_yfinance(symbol, market)
    source = "yfinance（Yahoo Finance）"
    if not rows:
        rows = fetch_with_chart_api(symbol, market)
        source = "Yahoo Finance chart API"
    return rows, source


# ============================================================
# 指標與統計（公式與前端 JS 版一致，頁面方法區有說明）
# ============================================================
def daily_returns(closes):
    c = np.asarray(closes, dtype=float)
    return c[1:] / c[:-1] - 1.0


def rsi_series(closes, period=14):
    """Wilder 平滑 RSI。"""
    c = np.asarray(closes, dtype=float)
    out = [None] * len(c)
    if len(c) <= period:
        return out
    diff = np.diff(c)
    gain = np.where(diff > 0, diff, 0.0)
    loss = np.where(diff < 0, -diff, 0.0)
    avg_gain = gain[:period].mean()
    avg_loss = loss[:period].mean()
    for i in range(period, len(c)):
        if i > period:
            avg_gain = (avg_gain * (period - 1) + gain[i - 1]) / period
            avg_loss = (avg_loss * (period - 1) + loss[i - 1]) / period
        out[i] = 100.0 if avg_loss == 0 else 100 - 100 / (1 + avg_gain / avg_loss)
    return out


def ema_series(values, span):
    alpha = 2.0 / (span + 1)
    out, prev = [], None
    for v in values:
        prev = v if prev is None else alpha * v + (1 - alpha) * prev
        out.append(prev)
    return out


def macd_latest(closes):
    """MACD(12,26,9) 最新值：DIF、訊號線、柱狀。"""
    ema12 = ema_series(closes, 12)
    ema26 = ema_series(closes, 26)
    dif = [a - b for a, b in zip(ema12, ema26)]
    signal = ema_series(dif, 9)
    return dif[-1], signal[-1], dif[-1] - signal[-1]


def max_drawdown(closes):
    c = np.asarray(closes, dtype=float)
    peak = np.maximum.accumulate(c)
    return float((c / peak - 1.0).min())


def period_return(closes, days):
    if len(closes) <= days:
        return None
    return closes[-1] / closes[-1 - days] - 1.0


def compute_stats(stock, benchmark_closes_by_date):
    # 對齊範本：報酬率用 Adj Close（含除息），走勢/現價用 Close
    closes = stock["close"]
    adj = stock["adj"]
    rets = daily_returns(adj)
    years = len(rets) / TRADING_DAYS
    cum = adj[-1] / adj[0] - 1.0
    ann_ret = (1 + cum) ** (1 / years) - 1 if years > 0 else 0.0
    ann_vol = float(rets.std(ddof=1) * math.sqrt(TRADING_DAYS))
    sharpe = (ann_ret - RISK_FREE_RATE) / ann_vol if ann_vol > 0 else 0.0

    # Beta：與基準以相同日期對齊後迴歸（Beta = Cov / Var）
    beta = None
    bench = benchmark_closes_by_date.get(stock["benchmark"], {})
    pairs = [(adj[i] / adj[i - 1] - 1,
              bench[d] / bench_prev - 1)
             for i, d in enumerate(stock["dates"])
             if i > 0 and d in bench
             for bench_prev in [bench.get(stock["dates"][i - 1])]
             if bench_prev]
    if len(pairs) > 60:
        x = np.array([p[1] for p in pairs])
        y = np.array([p[0] for p in pairs])
        if x.var(ddof=1) > 0:
            beta = float(np.cov(y, x, ddof=1)[0, 1] / x.var(ddof=1))

    rsi = rsi_series(closes)
    dif, sig, hist = macd_latest(closes)
    last_year = closes[-TRADING_DAYS:]
    return {
        "last_close": round(closes[-1], 2),
        "prev_close": round(closes[-2], 2),
        "day_change_pct": round((closes[-1] / closes[-2] - 1) * 100, 2),
        "cum_return_pct": round(cum * 100, 2),
        "ann_return_pct": round(ann_ret * 100, 2),
        "ann_vol_pct": round(ann_vol * 100, 2),
        "sharpe": round(sharpe, 3),
        "max_drawdown_pct": round(max_drawdown(adj) * 100, 2),
        "beta": round(beta, 3) if beta is not None else None,
        "win_rate_pct": round(float((rets > 0).mean() * 100), 2),
        "rsi14": round(rsi[-1], 2) if rsi[-1] is not None else None,
        "ma20": round(float(np.mean(closes[-20:])), 2),
        "ma60": round(float(np.mean(closes[-60:])), 2),
        "ma120": round(float(np.mean(closes[-120:])), 2),
        "macd_dif": round(dif, 4),
        "macd_signal": round(sig, 4),
        "macd_hist": round(hist, 4),
        "high_52w": round(max(last_year), 2),
        "low_52w": round(min(last_year), 2),
        "ret_1m_pct": _pct(period_return(adj, 21)),
        "ret_3m_pct": _pct(period_return(adj, 63)),
        "ret_6m_pct": _pct(period_return(adj, 126)),
        "ret_1y_pct": _pct(period_return(adj, 252)),
        # 範本 stats 8 項（其餘 5 項即上方 last_close/cum/ann_vol/max_dd/win_rate）
        "mean_daily_return_pct": round(float(rets.mean() * 100), 4),
        "best_day_pct": round(float(rets.max() * 100), 2),
        "worst_day_pct": round(float(rets.min() * 100), 2),
        "avg_volume": int(np.mean(stock["volume"][-20:])),
        "n_days": len(closes),
        "start_date": stock["dates"][0],
        "end_date": stock["dates"][-1],
    }


def _pct(x):
    return round(x * 100, 2) if x is not None else None


# ============================================================
# 邏輯迴歸：預測隔日漲跌（手寫梯度下降，時間切分避免資料洩漏）
# ============================================================
FEATURE_NAMES = ["前1日報酬", "前5日報酬", "前20日報酬", "RSI(置中)",
                 "MA20乖離", "MA60乖離", "20日波動", "量比(對20日均量)"]


def build_features(stock):
    """特徵 X[t] 只用 t 日（含）以前資料，標籤 y[t] = t+1 日是否上漲。"""
    closes = np.asarray(stock["close"], dtype=float)
    adj = np.asarray(stock["adj"], dtype=float)
    volumes = np.asarray(stock["volume"], dtype=float)
    rsi = rsi_series(list(closes))
    rets = np.concatenate([[0.0], daily_returns(list(adj))])
    X, y = [], []
    for t in range(60, len(closes) - 1):
        ma20 = closes[t - 19:t + 1].mean()
        ma60 = closes[t - 59:t + 1].mean()
        vol_ma20 = volumes[t - 19:t + 1].mean()
        X.append([
            rets[t],
            closes[t] / closes[t - 5] - 1,
            closes[t] / closes[t - 20] - 1,
            ((rsi[t] or 50) - 50) / 50,
            closes[t] / ma20 - 1,
            closes[t] / ma60 - 1,
            rets[t - 19:t + 1].std(ddof=1),
            volumes[t] / vol_ma20 if vol_ma20 > 0 else 1.0,
        ])
        y.append(1 if adj[t + 1] > adj[t] else 0)
    # 最新一列特徵（預測「明日」用，標籤未知）
    t = len(closes) - 1
    latest = [
        rets[t], closes[t] / closes[t - 5] - 1, closes[t] / closes[t - 20] - 1,
        ((rsi[t] or 50) - 50) / 50,
        closes[t] / closes[t - 19:t + 1].mean() - 1,
        closes[t] / closes[t - 59:t + 1].mean() - 1,
        rets[t - 19:t + 1].std(ddof=1),
        volumes[t] / volumes[t - 19:t + 1].mean()
        if volumes[t - 19:t + 1].mean() > 0 else 1.0,
    ]
    return np.array(X), np.array(y, dtype=float), np.array(latest)


def train_logistic_regression(stock, epochs=800, lr=0.5, l2=0.01):
    X, y, latest = build_features(stock)
    split = int(len(X) * 0.7)               # 前 70% 訓練、後 30% 測試（時間切分）
    Xtr, Xte, ytr, yte = X[:split], X[split:], y[:split], y[split:]
    mu, sd = Xtr.mean(axis=0), Xtr.std(axis=0)
    sd[sd == 0] = 1.0
    Xtr_n, Xte_n = (Xtr - mu) / sd, (Xte - mu) / sd
    latest_n = (latest - mu) / sd

    w = np.zeros(X.shape[1])
    b = 0.0
    for _ in range(epochs):                  # 全批次梯度下降 + L2 正則化
        p = 1 / (1 + np.exp(-(Xtr_n @ w + b)))
        err = p - ytr
        w -= lr * (Xtr_n.T @ err / len(ytr) + l2 * w)
        b -= lr * err.mean()

    def prob(Xn):
        return 1 / (1 + np.exp(-(Xn @ w + b)))

    pred = (prob(Xte_n) >= 0.5).astype(float)
    acc = float((pred == yte).mean())
    baseline = float(max(yte.mean(), 1 - yte.mean()))  # 永遠猜多數類
    tp = int(((pred == 1) & (yte == 1)).sum())
    fp = int(((pred == 1) & (yte == 0)).sum())
    fn = int(((pred == 0) & (yte == 1)).sum())
    tn = int(((pred == 0) & (yte == 0)).sum())
    return {
        "feature_names": FEATURE_NAMES,
        "coefficients": [round(float(v), 4) for v in w],
        "train_n": int(split), "test_n": int(len(yte)),
        "test_accuracy_pct": round(acc * 100, 2),
        "baseline_accuracy_pct": round(baseline * 100, 2),
        "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "latest_prob_up_pct": round(float(prob(latest_n.reshape(1, -1))[0]) * 100, 2),
    }


def correlation_matrix(stocks_by_symbol):
    """10 檔代表股日報酬相關矩陣（兩兩以共同日期對齊）。"""
    series = {}
    for sym in CORRELATION_SYMBOLS:
        s = stocks_by_symbol[sym]
        series[sym] = {s["dates"][i]: s["adj"][i] / s["adj"][i - 1] - 1
                       for i in range(1, len(s["dates"]))}
    matrix = []
    for a in CORRELATION_SYMBOLS:
        row = []
        for b in CORRELATION_SYMBOLS:
            common = sorted(set(series[a]) & set(series[b]))
            x = np.array([series[a][d] for d in common])
            y = np.array([series[b][d] for d in common])
            row.append(round(float(np.corrcoef(x, y)[0, 1]), 3)
                       if len(common) > 60 else None)
        matrix.append(row)
    return {"symbols": CORRELATION_SYMBOLS, "matrix": matrix}


# ============================================================
# HTML 模板（資料以 __DATA_JSON__ 佔位，產生時注入快照）
# ============================================================
TEMPLATE = r'''<!DOCTYPE html>
<html lang="zh-Hant">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>FinScope AI 金融儀表板 — 多股票分析</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Noto+Sans+TC:wght@400;500;700&family=Noto+Serif+TC:wght@600;900&family=IBM+Plex+Mono:wght@400;600&display=swap" rel="stylesheet">
__ECHARTS_SCRIPT__
<style>
:root{
  --bg:#f6f2e9; --surface:#fffdf7; --surface2:#efe9db; --ink:#16233a; --muted:#5d6a80;
  --line:#d8d0bf; --accent:#0f4c5c; --accent2:#b8860b; --up:#c0392b; --down:#1e7d46;
  --chart-text:#41506a; --shadow:0 1px 0 rgba(22,35,58,.06);
}
body.dark{
  --bg:#101827; --surface:#182238; --surface2:#1f2c47; --ink:#ece5d3; --muted:#9aa7bd;
  --line:#2e3d5c; --accent:#7fc4d8; --accent2:#d9a441; --chart-text:#b8c3d6;
  --shadow:none;
}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);
  font-family:"Noto Sans TC",system-ui,sans-serif;font-size:15px;line-height:1.55}
.num,td,th,.kpi-value,.tape-item{font-variant-numeric:tabular-nums}
.mono{font-family:"IBM Plex Mono",monospace}
h1,h2,h3{font-family:"Noto Serif TC",serif;margin:0}
a{color:var(--accent)}
.wrap{max-width:1320px;margin:0 auto;padding:0 18px 48px}
/* ---- 頂欄 ---- */
header.top{border-bottom:3px double var(--ink);padding:20px 0 12px}
.top-row{display:flex;flex-wrap:wrap;gap:14px;align-items:flex-end;justify-content:space-between}
.brand{display:flex;gap:14px;align-items:center}
.brand svg{flex:none}
.brand h1{font-size:34px;letter-spacing:.02em;line-height:1.1}
.brand .sub{color:var(--muted);font-size:13px;margin-top:2px}
.meta-box{text-align:right;font-size:13px;color:var(--muted)}
.meta-box b{color:var(--ink)}
.controls{display:flex;gap:8px;flex-wrap:wrap;margin-top:10px}
button.ctl,select.ctl,input.ctl{background:var(--surface);color:var(--ink);
  border:1px solid var(--line);border-radius:4px;padding:6px 12px;font:inherit;font-size:13px;cursor:pointer}
button.ctl.active{background:var(--accent);color:#fff;border-color:var(--accent)}
body.dark button.ctl.active{color:#101827}
/* ---- ticker tape ---- */
.tape{overflow:hidden;border-bottom:1px solid var(--line);background:var(--surface);
  white-space:nowrap;padding:7px 0;font-size:13px}
.tape-track{display:inline-block;animation:tape 70s linear infinite}
.tape:hover .tape-track{animation-play-state:paused}
@keyframes tape{from{transform:translateX(0)}to{transform:translateX(-50%)}}
.tape-item{margin:0 18px;cursor:pointer}
.tape-item b{font-family:"IBM Plex Mono",monospace}
/* ---- 區塊與卡片 ---- */
section{margin-top:34px}
.sec-head{display:flex;align-items:baseline;gap:12px;border-bottom:2px solid var(--ink);
  padding-bottom:6px;margin-bottom:14px;flex-wrap:wrap}
.sec-head .no{font-family:"IBM Plex Mono",monospace;color:var(--accent2);font-weight:600}
.sec-head h2{font-size:23px}
.sec-head .note{color:var(--muted);font-size:13px;margin-left:auto;text-align:right}
.grid{display:grid;gap:14px}
.g-kpi{grid-template-columns:repeat(6,1fr)}
.g-2{grid-template-columns:1fr 1fr}
.g-3{grid-template-columns:repeat(3,1fr)}
.g-21{grid-template-columns:2fr 1fr}
.g-12{grid-template-columns:1fr 2fr}
.card{background:var(--surface);border:1px solid var(--line);border-radius:6px;
  padding:14px 16px;box-shadow:var(--shadow);min-width:0}
.card h3{font-size:16px;margin-bottom:2px}
.card .cap{color:var(--muted);font-size:12px;margin-bottom:8px}
.src{color:var(--muted);font-size:11px;border-top:1px dotted var(--line);
  padding-top:6px;margin-top:8px}
.chart{width:100%;height:320px}
.chart.tall{height:420px}.chart.short{height:210px}.chart.xs{height:150px}
.chart-fallback{padding:28px 12px;text-align:center;color:var(--muted);font-size:13px}
/* KPI */
.kpi-label{font-size:12px;color:var(--muted);letter-spacing:.08em}
.kpi-value{font-size:25px;font-weight:700;font-family:"IBM Plex Mono",monospace;line-height:1.25}
.kpi-delta{font-size:13px;font-family:"IBM Plex Mono",monospace}
.spark{display:block;margin-top:6px}
/* 表格 */
.tbl-wrap{overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:13px}
th,td{padding:7px 9px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}
th:first-child,td:first-child{text-align:left}
th{color:var(--muted);font-weight:500;border-bottom:2px solid var(--ink)}
th.sortable{cursor:pointer;user-select:none}
th.sortable:hover{color:var(--accent)}
tbody tr{cursor:pointer}
tbody tr:hover{background:var(--surface2)}
tr.selected{background:var(--surface2);outline:1px solid var(--accent2)}
.sym{font-family:"IBM Plex Mono",monospace;font-weight:600}
.tag{display:inline-block;font-size:11px;border:1px solid var(--line);border-radius:3px;
  padding:0 5px;color:var(--muted);margin-left:6px}
/* 滑桿列 */
.slider-row{display:grid;grid-template-columns:150px 1fr 70px;gap:10px;align-items:center;margin:8px 0;font-size:13px}
input[type=range]{width:100%;accent-color:var(--accent)}
.metric-line{display:flex;flex-wrap:wrap;gap:16px;font-size:13px;margin-top:10px}
.metric-line b{font-family:"IBM Plex Mono",monospace;font-size:16px}
.summary{font-size:15px;line-height:1.9}
.badge{display:inline-block;background:var(--accent);color:#fff;font-size:11px;
  border-radius:3px;padding:1px 7px;letter-spacing:.06em;vertical-align:2px}
body.dark .badge{color:#101827}
.badge.sim{background:var(--accent2)}
footer{margin-top:44px;border-top:3px double var(--ink);padding-top:14px;
  color:var(--muted);font-size:13px}
.methods{columns:2;column-gap:36px;font-size:13.5px}
.methods h3{font-size:15px;margin:14px 0 4px;break-after:avoid}
.methods p,.methods li{margin:4px 0}
.live-grid{display:grid;grid-template-columns:repeat(3,1fr);gap:14px}
.live-price{font-size:28px;font-family:"IBM Plex Mono",monospace;font-weight:600}
@media(max-width:1000px){.g-kpi{grid-template-columns:repeat(3,1fr)}
  .g-2,.g-3,.g-21,.g-12,.live-grid{grid-template-columns:1fr}
  .methods{columns:1}.brand h1{font-size:26px}.meta-box{text-align:left}}
@media(max-width:560px){.g-kpi{grid-template-columns:repeat(2,1fr)}
  .chart{height:260px}.chart.tall{height:320px}}
@media print{.tape,.controls{display:none}body{background:#fff}}
</style>
</head>
<body>
<div class="tape" aria-label="股票漲跌跑馬燈"><div class="tape-track" id="tapeTrack"></div></div>
<div class="wrap">
<header class="top">
  <div class="top-row">
    <div class="brand">
      <!-- 自製 SVG Logo：K 線柱 + 趨勢折線 -->
      <svg width="54" height="54" viewBox="0 0 54 54" role="img" aria-label="FinScope Logo">
        <rect x="2" y="2" width="50" height="50" fill="none" stroke="currentColor" stroke-width="2.5"/>
        <line x1="14" y1="12" x2="14" y2="34" stroke="#c0392b" stroke-width="2"/>
        <rect x="10" y="18" width="8" height="11" fill="#c0392b"/>
        <line x1="27" y1="20" x2="27" y2="42" stroke="#1e7d46" stroke-width="2"/>
        <rect x="23" y="26" width="8" height="11" fill="#1e7d46"/>
        <line x1="40" y1="8" x2="40" y2="28" stroke="#c0392b" stroke-width="2"/>
        <rect x="36" y="12" width="8" height="11" fill="#c0392b"/>
        <polyline points="8,40 20,32 31,35 46,16" fill="none" stroke="#b8860b" stroke-width="2.5"/>
      </svg>
      <div>
        <h1>FinScope <span style="font-size:20px">AI 金融儀表板</span></h1>
        <div class="sub">多股票宇宙總覽 × 主標的深度分析 × 回測實驗室 — 台股與美股共 <span id="universeCount"></span> 檔</div>
      </div>
    </div>
    <div class="meta-box">
      <div>銘傳大學 管理學院 財務金融學系</div>
      <div>「與 Python 金融計算」期末報告</div>
      <div>學號 <b class="mono" id="studentId"></b>　姓名 <b id="studentName"></b></div>
      <div>資料截止 <b class="mono" id="dataAsOf"></b>　產生時間 <span class="mono" id="generatedAt"></span></div>
      <div class="controls" style="justify-content:flex-end">
        <button class="ctl" id="colorToggle" title="切換漲跌顏色慣例">漲跌色：台股慣例（紅漲綠跌）</button>
        <button class="ctl" id="themeToggle">深色模式</button>
      </div>
    </div>
  </div>
</header>

<!-- 01 總覽 -->
<section id="overview">
  <div class="sec-head"><span class="no">01</span><h2>市場總覽</h2>
    <span class="note">主標的 <b id="mainName1"></b>（點下方總表任一列可切換）</span></div>
  <div class="grid g-kpi" id="kpiGrid"></div>
  <div class="grid g-3" style="margin-top:14px">
    <div class="card"><h3>市場廣度</h3><div class="cap">今日上漲 / 下跌 / 平盤家數（全宇宙）</div>
      <div class="chart short" id="breadthChart"></div>
      <div class="src">真實資料：Yahoo Finance 日線快照，資料截止日見頁首。</div></div>
    <div class="card"><h3>累積報酬分佈</h3><div class="cap">全宇宙2024 年起累積報酬（%）直方圖</div>
      <div class="chart short" id="histChart"></div>
      <div class="src">真實資料：Yahoo Finance；報酬以 Adj Close 計算（含除息還原）。</div></div>
    <div class="card"><h3>恐懼與貪婪指數</h3><div class="cap">加密貨幣市場情緒（0 極度恐懼 – 100 極度貪婪）</div>
      <div class="chart short" id="fearChart"></div>
      <div class="src" id="fearSrc">即時資料：Alternative.me Fear &amp; Greed Index（署名）</div></div>
  </div>
  <div class="grid g-21" style="margin-top:14px">
    <div class="card"><h3>族群平均累積報酬</h3><div class="cap">依族群分組，2024 年起平均累積報酬（%）</div>
      <div class="chart short" id="sectorChart"></div>
      <div class="src">真實資料：Yahoo Finance；族群為作者分類，ETF 基準不計入平均。</div></div>
    <div class="card"><h3>規則式自動摘要</h3><div class="cap"><span class="badge">規則式自動摘要</span> 依指標門檻產生的敘述，非生成式 AI</div>
      <p class="summary" id="autoSummary"></p>
      <div class="src">真實資料計算：趨勢（MA 排列）、RSI 區間、波動、相對基準強弱。</div></div>
  </div>
</section>

<!-- 02 多股票總表 -->
<section id="universe">
  <div class="sec-head"><span class="no">02</span><h2>多股票總表</h2>
    <span class="note">點欄位標題排序、點列切換主標的</span></div>
  <div class="controls" style="margin:0 0 10px">
    <input class="ctl" id="searchBox" type="search" placeholder="搜尋代號或名稱…" style="min-width:200px">
    <button class="ctl filter-btn active" data-market="ALL">全部</button>
    <button class="ctl filter-btn" data-market="US">美股</button>
    <button class="ctl filter-btn" data-market="TW">台股</button>
  </div>
  <div class="card tbl-wrap"><table id="stockTable">
    <thead><tr id="stockHead"></tr></thead><tbody id="stockBody"></tbody>
  </table>
  <div class="src">真實資料：Yahoo Finance 日線（台股 .TW）；報酬以 Adj Close 計算（含除息還原）；Sharpe 無風險利率假設年化 2%；Beta 對各自基準（美股 SPY、台股 0050）。</div></div>
  <div class="card" style="margin-top:14px"><h3>報酬熱力圖（Treemap）</h3>
    <div class="cap">面積 = 近 20 日平均成交金額代理（均量 × 現價），顏色 = 2024 年起累積報酬</div>
    <div class="chart" id="treemapChart"></div>
    <div class="src">真實資料：Yahoo Finance；成交金額為代理值，台美股幣別不同僅供相對比較。</div></div>
</section>

<!-- 03 主標的深度分析 -->
<section id="deep">
  <div class="sec-head"><span class="no">03</span><h2>主標的深度分析：<span id="mainName2"></span></h2>
    <span class="note">基準 <b id="benchName"></b></span></div>
  <div class="controls" id="periodBtns" style="margin:0 0 10px">
    <button class="ctl period-btn" data-days="21">1M</button>
    <button class="ctl period-btn" data-days="63">3M</button>
    <button class="ctl period-btn" data-days="126">6M</button>
    <button class="ctl period-btn" data-days="252">1Y</button>
    <button class="ctl period-btn active" data-days="0">全部（2024 年起）</button>
  </div>
  <div class="card"><h3>K 線、移動平均與成交量</h3>
    <div class="cap">蠟燭圖 + MA20 / MA60 / MA120，下方成交量；可拖曳縮放（dataZoom）</div>
    <div class="chart tall" id="klineChart"></div>
    <div class="src">真實資料：Yahoo Finance OHLCV 日線；MA 為簡單移動平均。</div></div>
  <div class="grid g-2" style="margin-top:14px">
    <div class="card"><h3>RSI（14）</h3><div class="cap">相對強弱指標，70 以上偏超買、30 以下偏超賣</div>
      <div class="chart xs" id="rsiChart"></div>
      <div class="src">真實資料計算：Wilder 平滑 RSI。</div></div>
    <div class="card"><h3>MACD（12, 26, 9）</h3><div class="cap">DIF、訊號線與柱狀圖</div>
      <div class="chart xs" id="macdChart"></div>
      <div class="src">真實資料計算：EMA 差離。</div></div>
  </div>
  <div class="grid g-2" style="margin-top:14px">
    <div class="card"><h3>與基準的正規化績效</h3><div class="cap">期初 = 100，主標的 vs 基準</div>
      <div class="chart" id="normChart"></div>
      <div class="src">真實資料：Yahoo Finance；以共同交易日對齊。</div></div>
    <div class="card"><h3>回撤曲線</h3><div class="cap">距歷史高點的跌幅（%），全期間</div>
      <div class="chart" id="ddChart"></div>
      <div class="src">真實資料計算：收盤價 / 歷史最高收盤價 − 1。</div></div>
  </div>
  <div class="card" style="margin-top:14px"><h3>月報酬熱力圖</h3>
    <div class="cap">主標的各年各月報酬率（%）</div>
    <div class="chart short" id="monthChart"></div>
    <div class="src">真實資料計算：月底收盤價月增率。</div></div>
</section>

<!-- 04 風險與相關性 -->
<section id="risk">
  <div class="sec-head"><span class="no">04</span><h2>風險統計與相關性</h2>
    <span class="note">2024 年起日報酬計算</span></div>
  <div class="grid g-2">
    <div class="card"><h3>風險–報酬散佈圖</h3>
      <div class="cap">x = 年化波動（%），y = 年化報酬（%），點大小依 Sharpe</div>
      <div class="chart" id="scatterChart"></div>
      <div class="src">真實資料計算：Yahoo Finance；右下（低波動高報酬）較佳。</div></div>
    <div class="card"><h3>日報酬相關性熱力圖</h3>
      <div class="cap">10 檔代表股，Pearson 相關係數（共同交易日）</div>
      <div class="chart" id="corrChart"></div>
      <div class="src">真實資料計算：Yahoo Finance 日報酬。</div></div>
  </div>
  <div class="card tbl-wrap" style="margin-top:14px"><h3>全宇宙報酬／風險統計表</h3>
    <div class="cap">累積與年化報酬、波動、Sharpe、最大回撤、Beta、勝率、RSI、均線</div>
    <table id="riskTable"><thead><tr id="riskHead"></tr></thead>
    <tbody id="riskBody"></tbody></table>
    <div class="src">真實資料：Yahoo Finance；Sharpe 無風險利率假設年化 2%；勝率 = 上漲日數比例。</div></div>
</section>

<!-- 05 回測實驗室 -->
<section id="backtest">
  <div class="sec-head"><span class="no">05</span><h2>回測實驗室：均線交叉策略</h2>
    <span class="note">主標的 <b id="mainName3"></b>，全期間</span></div>
  <div class="card">
    <div class="slider-row"><label>快速均線（日）</label>
      <input type="range" id="fastMa" min="3" max="60" value="10"><span class="mono" id="fastMaVal">10</span></div>
    <div class="slider-row"><label>慢速均線（日）</label>
      <input type="range" id="slowMa" min="20" max="240" value="60"><span class="mono" id="slowMaVal">60</span></div>
    <div class="slider-row"><label>單邊交易成本（bps）</label>
      <input type="range" id="feeBps" min="0" max="50" value="10"><span class="mono" id="feeBpsVal">10</span></div>
    <div class="chart" id="btChart"></div>
    <div class="metric-line" id="btMetrics"></div>
    <div class="src">真實資料回測：訊號於 t 日收盤產生、t+1 日起持有（避免未來函數）；
      快線在慢線上方持有、否則空手；每次換倉扣單邊成本；未計稅、滑價與股息。
      回測績效不代表未來表現。</div>
  </div>
</section>

<!-- 06 AI 統計模型與蒙地卡羅 -->
<section id="ai">
  <div class="sec-head"><span class="no">06</span><h2>AI／統計模型與情境模擬</h2>
    <span class="note">誠實標示：統計模型，非生成式 AI</span></div>
  <div class="grid g-3">
    <div class="card"><h3>隔日上漲機率（邏輯迴歸）</h3>
      <div class="cap">主標的 <span id="mainName4"></span>，特徵：落後報酬、RSI、均線乖離、波動、量比</div>
      <div class="chart short" id="mlGauge"></div>
      <div class="metric-line" id="mlMetrics" style="flex-direction:column;gap:4px"></div>
      <div class="src">真實資料訓練：時間切分前 70% 訓練、後 30% 測試；
        準確率與「永遠猜多數類」基準並列，不誇大。非投資建議。</div></div>
    <div class="card"><h3>模型係數</h3><div class="cap">標準化特徵的邏輯迴歸係數（正 = 推升上漲機率）</div>
      <div class="chart" id="coefChart"></div>
      <div class="src">真實資料訓練：手寫梯度下降 + L2 正則化（見 build_dashboard.py）。</div></div>
    <div class="card"><h3>測試集混淆矩陣</h3><div class="cap">後 30% 時間區間的預測 vs 實際</div>
      <div class="chart" id="cmChart"></div>
      <div class="src">真實資料評估：門檻機率 0.5。</div></div>
  </div>

  <div class="card" style="margin-top:14px">
    <h3>多代理人訊號共識 <span class="badge">規則式代理人，非生成式 AI</span></h3>
    <div class="cap">四位規則式代理人各看一組指標給多／空／中立，信心度由指標距離換算（非亂數）</div>
    <div class="grid g-kpi" id="agentCards" style="grid-template-columns:repeat(4,1fr)"></div>
    <div class="grid g-21" style="margin-top:10px;align-items:center">
      <div class="chart short" id="consensusGauge"></div>
      <p class="summary" id="consensusText"></p>
    </div>
    <div class="src">真實資料計算：趨勢（MA 排列）、動能（RSI/MACD）、風險（波動/回撤）、
      相對強弱（vs 基準）。此為挑戰加分的規則式共識面板，非生成式 AI 觀點，非投資建議。</div>
  </div>
  <div class="card" style="margin-top:14px">
    <h3>蒙地卡羅情境模擬 <span class="badge sim">模擬資料</span></h3>
    <div class="cap">幾何布朗運動（GBM）：以主標的近 1 年日報酬平均與波動估計參數，前端即時模擬</div>
    <div class="slider-row"><label>模擬天數</label>
      <input type="range" id="mcDays" min="20" max="252" value="120"><span class="mono" id="mcDaysVal">120</span></div>
    <div class="slider-row"><label>路徑數</label>
      <input type="range" id="mcPaths" min="100" max="2000" step="100" value="800"><span class="mono" id="mcPathsVal">800</span></div>
    <button class="ctl" id="mcRerun">換一組隨機種子重跑</button>
    <div class="chart" id="mcChart" style="margin-top:10px"></div>
    <div class="metric-line" id="mcMetrics"></div>
    <div class="src">模擬資料：GBM 假設報酬常態獨立，與真實市場有差距；扇形為 5/25/50/75/95 百分位，僅供情境想像，非預測、非投資建議。</div>
  </div>
</section>

<!-- 07 投資組合 -->
<section id="portfolio">
  <div class="sec-head"><span class="no">07</span><h2>投資組合實驗室</h2>
    <span class="note">權重自動正規化為 100%，每日再平衡假設</span></div>
  <div class="grid g-12">
    <div class="card"><h3>權重調整</h3><div class="cap">5 檔預設組合（台美股混合）</div>
      <div id="pfSliders"></div>
      <div class="chart short" id="pfDonut"></div>
      <div class="src">真實資料計算：各股以當地幣別報酬計，未做匯率換算（簡化假設，頁面明示）。</div></div>
    <div class="card"><h3>組合權益曲線 vs SPY</h3><div class="cap">期初 = 100，共同交易日</div>
      <div class="chart" id="pfChart"></div>
      <div class="metric-line" id="pfMetrics"></div>
      <div class="src">真實資料回測：每日再平衡、未計交易成本與股息；不代表未來表現。</div></div>
  </div>
</section>

<!-- 08 即時層 -->
<section id="live">
  <div class="sec-head"><span class="no">08</span><h2>即時市場（免費公開 API）</h2>
    <span class="note" id="liveStatus">載入中…</span></div>
  <div class="live-grid">
    <div class="card"><h3>BTC / USDT</h3><div class="cap">比特幣即時價與 24 小時漲跌</div>
      <div class="live-price" id="btcPrice">—</div><div class="kpi-delta" id="btcChange"></div>
      <div class="src">即時資料：Binance 公開行情 API（data-api.binance.vision），免金鑰。</div></div>
    <div class="card"><h3>ETH / USDT</h3><div class="cap">以太幣即時價與 24 小時漲跌</div>
      <div class="live-price" id="ethPrice">—</div><div class="kpi-delta" id="ethChange"></div>
      <div class="src">即時資料：Binance 公開行情 API，免金鑰。</div></div>
    <div class="card"><h3>USD / TWD</h3><div class="cap">美元兌新台幣（央行參考匯率，每日更新）</div>
      <div class="live-price" id="fxPrice">—</div><div class="kpi-delta" id="fxDate"></div>
      <div class="src">即時資料：Frankfurter API（多國央行參考匯率），非盤中跳動報價。</div></div>
  </div>
</section>

<!-- 09 方法與來源 -->
<section id="methods">
  <div class="sec-head"><span class="no">09</span><h2>方法、假設與資料來源</h2></div>
  <div class="card"><div class="methods">
    <h3>資料來源（真實資料）</h3>
    <p>股票日線 OHLCV：Yahoo Finance（Python 以 yfinance 抓取，無 yfinance 時以 requests
    呼叫 Yahoo Finance chart API，同一資料源；台股代號加 .TW）。期間2024 年起，
    快照截止日見頁首。報酬為報酬以 Adj Close 計算（含除息還原）再投資。</p>
    <p>即時層：Binance 公開行情 API（BTC/ETH）、Frankfurter（USD/TWD 央行參考匯率）、
    Alternative.me 恐懼與貪婪指數（依其要求署名）。即時 API 失敗時頁面顯示降級提示，
    快照圖表不受影響。</p>
    <h3>模擬資料標示</h3>
    <p>只有「蒙地卡羅情境模擬」為模擬資料，區塊有橘色「模擬資料」標籤；
    其餘圖表皆為真實資料或其計算結果。「規則式自動摘要」與「多代理人訊號共識」為指標門檻規則產生的文字與分數，
    不是生成式 AI 的觀點。</p>
    <h3>指標公式</h3>
    <ul>
      <li>MA(n)：最近 n 日收盤價簡單平均。</li>
      <li>RSI(14)：Wilder 平滑，RSI = 100 − 100/(1+平均漲幅/平均跌幅)。</li>
      <li>MACD(12,26,9)：EMA12 − EMA26 為 DIF，其 9 日 EMA 為訊號線。</li>
      <li>年化報酬 = (期末/期初)^(252/天數) − 1；年化波動 = 日報酬標準差 × √252。</li>
      <li>Sharpe = (年化報酬 − 2%) / 年化波動（無風險利率假設年化 2%）。</li>
      <li>最大回撤 = min(收盤價 / 歷史最高收盤價 − 1)。</li>
      <li>Beta = Cov(標的日報酬, 基準日報酬) / Var(基準日報酬)，共同交易日對齊。</li>
      <li>勝率 = 上漲交易日比例。</li>
    </ul>
    <h3>回測假設</h3>
    <p>均線交叉：t 日收盤訊號、t+1 日持有，避免未來函數；換倉扣使用者設定的單邊成本；
    未計稅、滑價、股息。投資組合假設每日再平衡、未計成本、台美股未做匯率換算。</p>
    <h3>統計模型</h3>
    <p>邏輯迴歸預測隔日漲跌，特徵只用當日（含）以前資料；前 70% 時間訓練、後 30% 測試，
    並與「永遠猜多數類」基準準確率並列。股價方向本質接近隨機，模型價值在方法示範，
    不應作為交易依據。</p>
    <h3>AI 輔助開發揭露</h3>
    <p>本網站由 AI 工具輔助開發（程式碼、版面與文字草稿），作者負責選題、檢查數值與
    圖表解讀；AI 對話紀錄依課程規定另行繳交。圖表函式庫 Apache ECharts 5.5.0
    （Apache-2.0，建置時內嵌於本檔，離線開啟圖表仍可顯示；字體為 CDN 載入，
    無網路時自動退回系統字體）。
    版面設計參考高星開源儀表板（shadcn/ui、Tabler、OpenBB）的資訊架構，未複製其程式碼。</p>
    <h3>免責聲明</h3>
    <p>本頁為課程作業與教育用途，非投資建議；歷史與回測績效不代表未來表現。</p>
  </div></div>
</section>

<footer>
  FinScope AI 金融儀表板 — <span id="footMeta"></span><br>
  資料：Yahoo Finance 快照（真實資料）＋ Binance / Frankfurter / Alternative.me 即時 API；
  蒙地卡羅區塊為模擬資料。非投資建議。
</footer>
</div>
<script>
"use strict";
const DATA = __DATA_JSON__;
const STOCKS = DATA.stocks;
const bySym = {}; STOCKS.forEach(s => bySym[s.symbol] = s);
const state = {
  main: DATA.meta.default_ticker,
  periodDays: 0,               // 0 = 全部
  twColors: true,              // true: 紅漲綠跌（台股慣例）
  dark: false,
  marketFilter: "ALL",
  search: "",
  sortKey: "cum_return_pct", sortDir: -1,
  mcSeed: 42,
};
const charts = {};
const $ = id => document.getElementById(id);
const fmt = (x, d=2) => x === null || x === undefined || isNaN(x) ? "—" :
  Number(x).toLocaleString("en-US", {minimumFractionDigits:d, maximumFractionDigits:d});
const pct = (x, d=2) => x === null || x === undefined || isNaN(x) ? "—" :
  (x > 0 ? "+" : "") + fmt(x, d) + "%";
const upColor = () => state.twColors ? "#c0392b" : "#1e7d46";
const downColor = () => state.twColors ? "#1e7d46" : "#c0392b";
const colorOf = x => x > 0 ? upColor() : x < 0 ? downColor() : "var(--muted)";
const mainStock = () => bySym[state.main];
const benchStock = () => bySym[mainStock().benchmark];
const axisStyle = () => ({axisLabel:{color:getComputedStyle(document.body)
  .getPropertyValue("--chart-text")}, axisLine:{lineStyle:{color:"#9aa3b2"}},
  splitLine:{lineStyle:{color:"rgba(130,140,160,.18)"}}});
const legendStyle = () => ({textStyle:{color:getComputedStyle(document.body)
  .getPropertyValue("--chart-text")}, top:0});

/* ---------- 前端指標（公式與 Python 端一致） ---------- */
function sma(arr, n){ const out = new Array(arr.length).fill(null); let sum = 0;
  for(let i=0;i<arr.length;i++){ sum += arr[i]; if(i>=n) sum -= arr[i-n];
    if(i>=n-1) out[i] = sum/n; } return out; }
function ema(arr, span){ const a = 2/(span+1), out=[]; let prev=null;
  for(const v of arr){ prev = prev===null ? v : a*v+(1-a)*prev; out.push(prev); } return out; }
function rsiSeries(closes, period=14){ const out=new Array(closes.length).fill(null);
  if(closes.length<=period) return out;
  let g=0,l=0;
  for(let i=1;i<=period;i++){ const d=closes[i]-closes[i-1];
    if(d>0)g+=d; else l-=d; }
  g/=period; l/=period;
  out[period]= l===0?100:100-100/(1+g/l);
  for(let i=period+1;i<closes.length;i++){ const d=closes[i]-closes[i-1];
    g=(g*(period-1)+Math.max(d,0))/period;
    l=(l*(period-1)+Math.max(-d,0))/period;
    out[i]= l===0?100:100-100/(1+g/l); }
  return out; }
function macdSeries(closes){ const e12=ema(closes,12), e26=ema(closes,26);
  const dif=e12.map((v,i)=>v-e26[i]); const sig=ema(dif,9);
  return {dif, sig, hist:dif.map((v,i)=>v-sig[i])}; }
function drawdowns(closes){ let peak=-Infinity;
  return closes.map(c=>{ peak=Math.max(peak,c); return (c/peak-1)*100; }); }
function slicePeriod(s){ const n=state.periodDays;
  if(!n || n>=s.dates.length) return {start:0};
  return {start:s.dates.length-n}; }
function alignedPair(a,b){ const bMap={}; b.dates.forEach((d,i)=>bMap[d]=b.close[i]);
  const dates=[], av=[], bv=[];
  a.dates.forEach((d,i)=>{ if(d in bMap){ dates.push(d); av.push(a.close[i]); bv.push(bMap[d]); }});
  return {dates, av, bv}; }

/* ---------- ECharts 包裝（函式庫已內嵌；萬一缺失時降級，不空白） ---------- */
function setChart(id, option){
  const el=$(id); if(!el) return;
  if(typeof echarts==="undefined"){
    el.innerHTML='<div class="chart-fallback">圖表函式庫（ECharts）載入失敗，'+
      '請檢查網路後重新整理；下方表格與數值仍可閱讀。</div>'; return; }
  if(!charts[id]) charts[id]=echarts.init(el);
  charts[id].setOption(option, true);
}
window.addEventListener("resize", ()=>Object.values(charts).forEach(c=>c.resize()));

/* ---------- 頁首與 ticker tape ---------- */
function renderHeader(){
  $("studentId").textContent=DATA.meta.student_id;
  $("studentName").textContent=DATA.meta.student_name;
  $("dataAsOf").textContent=DATA.meta.data_as_of;
  $("generatedAt").textContent=DATA.meta.generated_at;
  $("universeCount").textContent=STOCKS.length;
  $("footMeta").textContent="學號 "+DATA.meta.student_id+" "+DATA.meta.student_name+
    "，資料截止 "+DATA.meta.data_as_of+"。";
  const items=STOCKS.map(s=>{
    const ch=s.stats.day_change_pct;
    return '<span class="tape-item" data-sym="'+s.symbol+'"><b>'+s.symbol+'</b> '+s.name+
      ' '+fmt(s.stats.last_close)+' <span style="color:'+colorOf(ch)+'">'+pct(ch)+'</span></span>';
  }).join("");
  $("tapeTrack").innerHTML=items+items;   // 複製一份做無縫捲動
  document.querySelectorAll(".tape-item").forEach(el=>
    el.addEventListener("click",()=>setMain(el.dataset.sym)));
}
function sparkline(values, w=120, h=30){
  const min=Math.min(...values), max=Math.max(...values), range=(max-min)||1;
  const pts=values.map((v,i)=>((i/(values.length-1))*w).toFixed(1)+","+
    (h-2-((v-min)/range)*(h-4)).toFixed(1)).join(" ");
  const col=values[values.length-1]>=values[0]?upColor():downColor();
  return '<svg class="spark" width="'+w+'" height="'+h+'" viewBox="0 0 '+w+' '+h+'">'+
    '<polyline points="'+pts+'" fill="none" stroke="'+col+'" stroke-width="1.6"/></svg>';
}

/* ---------- KPI 卡 ---------- */
function renderKpis(){
  const s=mainStock(), st=s.stats, cur=s.currency;
  const cards=[
    ["主標的現價", fmt(st.last_close)+" "+cur, pct(st.day_change_pct)+" 今日", st.day_change_pct],
    ["2024 年起累積報酬", pct(st.cum_return_pct), "年化 "+pct(st.ann_return_pct), st.cum_return_pct],
    ["Sharpe 比率", fmt(st.sharpe,3), "無風險利率假設 2%", st.sharpe],
    ["最大回撤", fmt(st.max_drawdown_pct)+"%", "全期間高點至低點", st.max_drawdown_pct],
    ["RSI（14）", fmt(st.rsi14,1), st.rsi14>=70?"偏超買":st.rsi14<=30?"偏超賣":"中性區間", 50-st.rsi14],
    ["Beta（對 "+s.benchmark+"）", fmt(st.beta,3), "年化波動 "+fmt(st.ann_vol_pct)+"%", 1-(st.beta||1)],
  ];
  $("kpiGrid").innerHTML=cards.map((c,i)=>
    '<div class="card"><div class="kpi-label">'+c[0]+'</div>'+
    '<div class="kpi-value" style="color:'+(i===0?colorOf(c[3]):"inherit")+'">'+c[1]+'</div>'+
    '<div class="kpi-delta" style="color:'+colorOf(c[3])+'">'+c[2]+'</div>'+
    (i===0?sparkline(s.close.slice(-60),150,32):"")+'</div>').join("");
  ["mainName1","mainName2","mainName3","mainName4"].forEach(id=>{
    if($(id)) $(id).textContent=s.symbol+" "+s.name; });
  $("benchName").textContent=s.benchmark+" "+benchStock().name;
}

/* ---------- 總覽圖表 ---------- */
function renderOverview(){
  let up=0,down=0,flat=0;
  STOCKS.forEach(s=>{ const c=s.stats.day_change_pct;
    if(c>0)up++; else if(c<0)down++; else flat++; });
  setChart("breadthChart",{tooltip:{trigger:"item"},
    legend:{...legendStyle(),bottom:0,top:"auto"},
    series:[{type:"pie",radius:["45%","72%"],center:["50%","46%"],
      label:{formatter:"{b} {c} 家",color:getComputedStyle(document.body).getPropertyValue("--chart-text")},
      data:[{name:"上漲",value:up,itemStyle:{color:upColor()}},
            {name:"下跌",value:down,itemStyle:{color:downColor()}},
            {name:"平盤",value:flat,itemStyle:{color:"#9aa3b2"}}]}]});
  const rets=STOCKS.filter(s=>!s.is_benchmark).map(s=>s.stats.cum_return_pct);
  const bins=[-100,-50,0,50,100,200,400,800,100000];
  const labels=["<-50","-50~0","0~50","50~100","100~200","200~400","400~800",">800"];
  const counts=new Array(labels.length).fill(0);
  rets.forEach(r=>{ for(let i=0;i<labels.length;i++)
    if(r>=bins[i]&&r<bins[i+1]){counts[i]++;break;} });
  setChart("histChart",{tooltip:{trigger:"axis"},
    grid:{left:36,right:10,top:26,bottom:44},
    xAxis:{type:"category",data:labels,name:"累積報酬 %",nameLocation:"middle",nameGap:28,...axisStyle()},
    yAxis:{type:"value",name:"家數",minInterval:1,...axisStyle()},
    series:[{type:"bar",data:counts,itemStyle:{color:"#0f4c5c"},name:"家數"}]});
  const sectors={};
  STOCKS.filter(s=>!s.is_benchmark).forEach(s=>{
    (sectors[s.sector]=sectors[s.sector]||[]).push(s.stats.cum_return_pct); });
  const secNames=Object.keys(sectors);
  const secAvg=secNames.map(k=>sectors[k].reduce((a,b)=>a+b,0)/sectors[k].length);
  setChart("sectorChart",{tooltip:{trigger:"axis",valueFormatter:v=>fmt(v,1)+"%"},
    grid:{left:96,right:30,top:16,bottom:30},
    xAxis:{type:"value",name:"平均累積報酬 %",...axisStyle()},
    yAxis:{type:"category",data:secNames,...axisStyle()},
    series:[{type:"bar",name:"族群平均",
      data:secAvg.map(v=>({value:+v.toFixed(2),
        itemStyle:{color:v>=0?upColor():downColor()}})),
      label:{show:true,position:"right",formatter:p=>fmt(p.value,0)+"%"}}]});
  renderSummary();
}
function renderSummary(){
  const s=mainStock(), st=s.stats, b=benchStock().stats;
  const trend=st.ma20>st.ma60&&st.ma60>st.ma120?"均線呈多頭排列（MA20 > MA60 > MA120），中長期趨勢向上"
    :st.ma20<st.ma60&&st.ma60<st.ma120?"均線呈空頭排列（MA20 < MA60 < MA120），中長期趨勢向下"
    :"均線糾結，趨勢方向不明確";
  const rsiTxt=st.rsi14>=70?"RSI "+fmt(st.rsi14,1)+" 位於超買區，短線追高風險較高"
    :st.rsi14<=30?"RSI "+fmt(st.rsi14,1)+" 位於超賣區，短線賣壓可能接近尾聲"
    :"RSI "+fmt(st.rsi14,1)+" 位於中性區間，動能未過熱也未過冷";
  const rel=st.cum_return_pct-b.cum_return_pct;
  const relTxt="2024 年起累積報酬 "+pct(st.cum_return_pct)+"，"+(rel>=0?"領先":"落後")+
    "基準 "+s.benchmark+"（"+pct(b.cum_return_pct)+"）"+fmt(Math.abs(rel),1)+" 個百分點";
  const riskTxt="年化波動 "+fmt(st.ann_vol_pct)+"%、最大回撤 "+fmt(st.max_drawdown_pct)+
    "%、Sharpe "+fmt(st.sharpe,2)+"，屬於"+(st.ann_vol_pct>35?"高波動":st.ann_vol_pct>20?"中波動":"低波動")+"標的";
  $("autoSummary").textContent=s.symbol+" "+s.name+"："+trend+"；"+rsiTxt+"。"+relTxt+"。"+riskTxt+
    "。以上為規則式自動摘要，僅整理指標狀態，不構成投資建議。";
}

/* ---------- 多股票總表 ---------- */
const TABLE_COLS=[
  ["symbol","代號"],["name","名稱"],["last_close","現價"],["day_change_pct","今日 %"],
  ["cum_return_pct","累積報酬 %"],["ann_return_pct","年化報酬 %"],
  ["ann_vol_pct","年化波動 %"],["sharpe","Sharpe"],["max_drawdown_pct","最大回撤 %"],
  ["rsi14","RSI"],["spark","近60日走勢"]];
function renderTable(){
  $("stockHead").innerHTML=TABLE_COLS.map(c=>
    '<th class="'+(c[0]!=="spark"?"sortable":"")+'" data-key="'+c[0]+'">'+c[1]+
    (state.sortKey===c[0]?(state.sortDir<0?" ▾":" ▴"):"")+"</th>").join("");
  document.querySelectorAll("#stockHead th.sortable").forEach(th=>
    th.addEventListener("click",()=>{
      const k=th.dataset.key;
      if(state.sortKey===k) state.sortDir*=-1;
      else{ state.sortKey=k; state.sortDir=-1; }
      renderTable(); }));
  let rows=STOCKS.filter(s=>
    (state.marketFilter==="ALL"||s.market===state.marketFilter) &&
    (s.symbol.toLowerCase().includes(state.search)||s.name.includes(state.search)));
  rows.sort((a,b)=>{
    const va=state.sortKey in a.stats?a.stats[state.sortKey]:a[state.sortKey];
    const vb=state.sortKey in b.stats?b.stats[state.sortKey]:b[state.sortKey];
    if(typeof va==="string") return va.localeCompare(vb)*state.sortDir;
    return ((va??-Infinity)-(vb??-Infinity))*state.sortDir; });
  $("stockBody").innerHTML=rows.map(s=>{ const st=s.stats;
    return '<tr data-sym="'+s.symbol+'" class="'+(s.symbol===state.main?"selected":"")+'">'+
    '<td class="sym">'+s.symbol+'<span class="tag">'+(s.market==="TW"?"台股":"美股")+"</span></td>"+
    "<td style='text-align:left'>"+s.name+"</td>"+
    "<td>"+fmt(st.last_close)+"</td>"+
    '<td style="color:'+colorOf(st.day_change_pct)+'">'+pct(st.day_change_pct)+"</td>"+
    '<td style="color:'+colorOf(st.cum_return_pct)+'">'+pct(st.cum_return_pct,1)+"</td>"+
    '<td style="color:'+colorOf(st.ann_return_pct)+'">'+pct(st.ann_return_pct,1)+"</td>"+
    "<td>"+fmt(st.ann_vol_pct,1)+"</td><td>"+fmt(st.sharpe,2)+"</td>"+
    '<td style="color:'+colorOf(st.max_drawdown_pct)+'">'+fmt(st.max_drawdown_pct,1)+"</td>"+
    "<td>"+fmt(st.rsi14,0)+"</td>"+
    "<td>"+sparkline(s.close.slice(-60),90,24)+"</td></tr>"; }).join("") ||
    '<tr><td colspan="11" style="text-align:center;color:var(--muted)">查無符合的股票</td></tr>';
  document.querySelectorAll("#stockBody tr[data-sym]").forEach(tr=>
    tr.addEventListener("click",()=>setMain(tr.dataset.sym)));
}
function renderTreemap(){
  const data=STOCKS.filter(s=>!s.is_benchmark).map(s=>({
    name:s.symbol+" "+s.name,
    value:Math.max(1,s.stats.avg_volume*s.stats.last_close/1e6),
    cum:s.stats.cum_return_pct,
    itemStyle:{color:s.stats.cum_return_pct>=0?upColor():downColor(),
      opacity:Math.min(.45+Math.abs(s.stats.cum_return_pct)/600,.95)}}));
  setChart("treemapChart",{tooltip:{formatter:p=>p.name+"<br>累積報酬 "+pct(p.data.cum,1)},
    series:[{type:"treemap",roam:false,nodeClick:false,breadcrumb:{show:false},
      label:{formatter:p=>p.name+"\n"+pct(p.data.cum,0),fontSize:12,color:"#fff"},
      itemStyle:{borderColor:"rgba(255,255,255,.6)",borderWidth:1.5},data}]});
}

/* ---------- 主標的深度分析 ---------- */
function renderDeep(){
  const s=mainStock(), b=benchStock();
  const {start}=slicePeriod(s);
  const dates=s.dates.slice(start);
  const ma20=sma(s.close,20).slice(start), ma60=sma(s.close,60).slice(start),
        ma120=sma(s.close,120).slice(start);
  const kdata=dates.map((d,i)=>{ const j=start+i;
    return [s.open[j],s.close[j],s.low[j],s.high[j]]; });
  const volData=dates.map((d,i)=>{ const j=start+i;
    return {value:s.volume[j],itemStyle:{color:s.close[j]>=s.open[j]?upColor():downColor()}}; });
  setChart("klineChart",{tooltip:{trigger:"axis",axisPointer:{type:"cross"}},
    legend:legendStyle(),
    grid:[{left:56,right:16,top:34,height:"58%"},{left:56,right:16,top:"74%",height:"14%"}],
    xAxis:[{type:"category",data:dates,...axisStyle()},
           {type:"category",data:dates,gridIndex:1,...axisStyle(),axisLabel:{show:false}}],
    yAxis:[{scale:true,name:"價格 ("+s.currency+")",...axisStyle()},
           {gridIndex:1,name:"成交量",...axisStyle(),
            axisLabel:{color:getComputedStyle(document.body).getPropertyValue("--chart-text"),
              formatter:v=>(v/1e6).toFixed(0)+"M"}}],
    dataZoom:[{type:"inside",xAxisIndex:[0,1]},{type:"slider",xAxisIndex:[0,1],bottom:2,height:18}],
    series:[
      {name:s.symbol+" K線",type:"candlestick",data:kdata,
       itemStyle:{color:upColor(),color0:downColor(),
         borderColor:upColor(),borderColor0:downColor()}},
      {name:"MA20",type:"line",data:ma20,smooth:true,symbol:"none",
       lineStyle:{width:1.4,color:"#b8860b"}},
      {name:"MA60",type:"line",data:ma60,smooth:true,symbol:"none",
       lineStyle:{width:1.4,color:"#0f4c5c"}},
      {name:"MA120",type:"line",data:ma120,smooth:true,symbol:"none",
       lineStyle:{width:1.4,color:"#7a5c9e"}},
      {name:"成交量",type:"bar",xAxisIndex:1,yAxisIndex:1,data:volData}]});
  const rsi=rsiSeries(s.close).slice(start);
  setChart("rsiChart",{tooltip:{trigger:"axis",valueFormatter:v=>fmt(v,1)},
    grid:{left:40,right:12,top:22,bottom:26},
    xAxis:{type:"category",data:dates,...axisStyle()},
    yAxis:{min:0,max:100,name:"RSI",...axisStyle()},
    series:[{name:"RSI(14)",type:"line",data:rsi,symbol:"none",
      lineStyle:{color:"#0f4c5c",width:1.6},
      markLine:{silent:true,symbol:"none",label:{formatter:"{c}"},
        lineStyle:{color:"#b8860b",type:"dashed"},
        data:[{yAxis:70},{yAxis:30}]}}]});
  const m=macdSeries(s.close);
  setChart("macdChart",{tooltip:{trigger:"axis"},legend:legendStyle(),
    grid:{left:48,right:12,top:30,bottom:26},
    xAxis:{type:"category",data:dates,...axisStyle()},
    yAxis:{name:"MACD",...axisStyle()},
    series:[
      {name:"柱狀",type:"bar",
       data:m.hist.slice(start).map(v=>({value:+v.toFixed(4),
         itemStyle:{color:v>=0?upColor():downColor()}}))},
      {name:"DIF",type:"line",data:m.dif.slice(start),symbol:"none",
       lineStyle:{color:"#0f4c5c",width:1.5}},
      {name:"訊號線",type:"line",data:m.sig.slice(start),symbol:"none",
       lineStyle:{color:"#b8860b",width:1.5}}]});
  // 正規化績效（Adj Close，共同交易日，依期間切片）
  const pair=alignedPair({dates:s.dates,close:s.adj},{dates:b.dates,close:b.adj});
  const pStart=state.periodDays?Math.max(0,pair.dates.length-state.periodDays):0;
  const pDates=pair.dates.slice(pStart);
  const norm=(arr)=>arr.slice(pStart).map(v=>+(v/arr[pStart]*100).toFixed(2));
  setChart("normChart",{tooltip:{trigger:"axis"},legend:legendStyle(),
    grid:{left:48,right:14,top:34,bottom:30},
    xAxis:{type:"category",data:pDates,name:"日期",...axisStyle()},
    yAxis:{scale:true,name:"正規化價值（期初=100）",...axisStyle()},
    series:[
      {name:s.symbol,type:"line",data:norm(pair.av),symbol:"none",
       lineStyle:{color:"#0f4c5c",width:2}},
      {name:b.symbol+"（基準）",type:"line",data:norm(pair.bv),symbol:"none",
       lineStyle:{color:"#b8860b",width:1.6,type:"dashed"}}]});
  setChart("ddChart",{tooltip:{trigger:"axis",valueFormatter:v=>fmt(v,1)+"%"},
    grid:{left:48,right:14,top:22,bottom:30},
    xAxis:{type:"category",data:s.dates,name:"日期",...axisStyle()},
    yAxis:{name:"回撤 %",...axisStyle()},
    series:[{name:"回撤",type:"line",data:drawdowns(s.adj).map(v=>+v.toFixed(2)),
      symbol:"none",lineStyle:{color:downColor(),width:1.4},
      areaStyle:{color:downColor(),opacity:.18}}]});
  // 月報酬熱力圖
  const monthEnd={};
  s.dates.forEach((d,i)=>{ monthEnd[d.slice(0,7)]=s.adj[i]; });
  const months=Object.keys(monthEnd).sort();
  const years=[...new Set(months.map(m=>m.slice(0,4)))];
  const cells=[]; let maxAbs=5;
  months.forEach((m,i)=>{ if(i===0) return;
    const r=(monthEnd[m]/monthEnd[months[i-1]]-1)*100;
    maxAbs=Math.max(maxAbs,Math.abs(r));
    cells.push([+m.slice(5,7)-1, years.indexOf(m.slice(0,4)), +r.toFixed(2)]); });
  setChart("monthChart",{tooltip:{formatter:p=>years[p.value[1]]+"-"+(p.value[0]+1)+
      " 月報酬 "+pct(p.value[2],1)},
    grid:{left:52,right:70,top:14,bottom:30},
    xAxis:{type:"category",data:["1月","2月","3月","4月","5月","6月","7月","8月","9月","10月","11月","12月"],
      name:"月份",...axisStyle(),splitArea:{show:false}},
    yAxis:{type:"category",data:years,name:"年",...axisStyle()},
    visualMap:{min:-maxAbs,max:maxAbs,calculable:true,orient:"vertical",
      right:2,top:"middle",text:["漲","跌"],
      inRange:{color:[downColor(),"#f6f2e9",upColor()]},
      textStyle:{color:getComputedStyle(document.body).getPropertyValue("--chart-text")}},
    series:[{name:"月報酬",type:"heatmap",data:cells,
      label:{show:true,formatter:p=>fmt(p.value[2],0),fontSize:10}}]});
}

/* ---------- 風險散佈、相關性、統計表 ---------- */
function renderRisk(){
  const pts=STOCKS.map(s=>({name:s.symbol+" "+s.name,
    value:[s.stats.ann_vol_pct,s.stats.ann_return_pct,
      Math.max(8,Math.min(30,10+s.stats.sharpe*8))],
    itemStyle:{color:s.market==="TW"?"#b8860b":"#0f4c5c",opacity:.85}}));
  setChart("scatterChart",{tooltip:{formatter:p=>p.name+"<br>年化波動 "+fmt(p.value[0],1)+
      "%<br>年化報酬 "+fmt(p.value[1],1)+"%"},
    grid:{left:52,right:20,top:26,bottom:44},
    xAxis:{type:"value",name:"年化波動 %",nameLocation:"middle",nameGap:28,...axisStyle()},
    yAxis:{type:"value",name:"年化報酬 %",...axisStyle()},
    series:[{type:"scatter",symbolSize:d=>d[2],data:pts,
      label:{show:true,formatter:p=>p.name.split(" ")[0],position:"top",fontSize:10,
        color:getComputedStyle(document.body).getPropertyValue("--chart-text")}}]});
  const corr=DATA.correlation, cells=[];
  corr.symbols.forEach((a,i)=>corr.symbols.forEach((b,j)=>
    cells.push([j,i,corr.matrix[i][j]])));
  setChart("corrChart",{tooltip:{formatter:p=>corr.symbols[p.value[1]]+" × "+
      corr.symbols[p.value[0]]+" 相關 "+fmt(p.value[2],2)},
    grid:{left:58,right:70,top:14,bottom:52},
    xAxis:{type:"category",data:corr.symbols,...axisStyle(),
      axisLabel:{color:getComputedStyle(document.body).getPropertyValue("--chart-text"),rotate:35}},
    yAxis:{type:"category",data:corr.symbols,...axisStyle()},
    visualMap:{min:-1,max:1,calculable:true,orient:"vertical",right:2,top:"middle",
      inRange:{color:["#1e7d46","#f6f2e9","#c0392b"]},
      textStyle:{color:getComputedStyle(document.body).getPropertyValue("--chart-text")}},
    series:[{type:"heatmap",data:cells,
      label:{show:true,formatter:p=>fmt(p.value[2],2),fontSize:10}}]});
  const cols=[["symbol","代號"],["cum_return_pct","累積 %"],["ann_return_pct","年化 %"],
    ["ann_vol_pct","波動 %"],["sharpe","Sharpe"],["max_drawdown_pct","最大回撤 %"],
    ["beta","Beta"],["win_rate_pct","勝率 %"],["rsi14","RSI"],
    ["ma20","MA20"],["ma60","MA60"],["ma120","MA120"],["high_52w","52週高"],["low_52w","52週低"]];
  $("riskHead").innerHTML=cols.map(c=>"<th>"+c[1]+"</th>").join("");
  $("riskBody").innerHTML=STOCKS.map(s=>"<tr data-sym='"+s.symbol+"' class='"+
    (s.symbol===state.main?"selected":"")+"'>"+cols.map(c=>{
      if(c[0]==="symbol") return "<td class='sym'>"+s.symbol+" "+s.name+"</td>";
      const v=s.stats[c[0]];
      const colored=["cum_return_pct","ann_return_pct","max_drawdown_pct"].includes(c[0]);
      return "<td"+(colored?' style="color:'+colorOf(v)+'"':"")+">"+
        (c[0].includes("pct")?fmt(v,1):fmt(v,2))+"</td>"; }).join("")+"</tr>").join("");
  document.querySelectorAll("#riskBody tr[data-sym]").forEach(tr=>
    tr.addEventListener("click",()=>setMain(tr.dataset.sym)));
}

/* ---------- 回測實驗室 ---------- */
function runBacktest(){
  const s=mainStock();
  let fast=+$("fastMa").value, slow=+$("slowMa").value;
  const fee=+$("feeBps").value/10000;
  $("fastMaVal").textContent=fast; $("slowMaVal").textContent=slow;
  $("feeBpsVal").textContent=$("feeBps").value;
  if(fast>=slow){ fast=Math.max(3,slow-1); $("fastMa").value=fast; $("fastMaVal").textContent=fast; }
  const maF=sma(s.close,fast), maS=sma(s.close,slow);
  // 訊號 t 日收盤產生，t+1 日持有：position[i] 由 i-1 日均線決定
  const equity=[100], hold=[100], stratRet=[];
  let pos=0, trades=0, tradeEntry=null; const tradeRets=[];
  for(let i=1;i<s.close.length;i++){
    const signal=(maF[i-1]!==null&&maS[i-1]!==null&&maF[i-1]>maS[i-1])?1:0;
    let cost=0;
    if(signal!==pos){
      cost=fee; trades++;
      if(signal===1) tradeEntry=s.adj[i];
      else if(tradeEntry) { tradeRets.push(s.adj[i]/tradeEntry-1-fee); tradeEntry=null; }
      pos=signal;
    }
    const r=s.adj[i]/s.adj[i-1]-1;
    const sr=pos*r-cost;
    stratRet.push(sr);
    equity.push(equity[i-1]*(1+sr));
    hold.push(hold[i-1]*(1+r));
  }
  if(tradeEntry) tradeRets.push(s.adj[s.adj.length-1]/tradeEntry-1);
  const mean=stratRet.reduce((a,b)=>a+b,0)/stratRet.length;
  const sd=Math.sqrt(stratRet.reduce((a,b)=>a+(b-mean)**2,0)/(stratRet.length-1));
  const sharpe=sd>0?(mean*252-DATA.meta.risk_free_rate)/(sd*Math.sqrt(252)):0;
  const mdd=Math.min(...drawdowns(equity));
  const winRate=tradeRets.length?tradeRets.filter(r=>r>0).length/tradeRets.length*100:0;
  setChart("btChart",{tooltip:{trigger:"axis"},legend:legendStyle(),
    grid:{left:52,right:16,top:34,bottom:30},
    xAxis:{type:"category",data:s.dates,name:"日期",...axisStyle()},
    yAxis:{scale:true,name:"權益（期初=100）",...axisStyle()},
    series:[
      {name:"均線策略 MA"+fast+"/"+slow,type:"line",data:equity.map(v=>+v.toFixed(2)),
       symbol:"none",lineStyle:{color:"#0f4c5c",width:2}},
      {name:"買入持有",type:"line",data:hold.map(v=>+v.toFixed(2)),symbol:"none",
       lineStyle:{color:"#b8860b",width:1.6,type:"dashed"}}]});
  $("btMetrics").innerHTML=
    "<span>策略總報酬 <b style='color:"+colorOf(equity.at(-1)-100)+"'>"+pct(equity.at(-1)-100,1)+"</b></span>"+
    "<span>買入持有 <b style='color:"+colorOf(hold.at(-1)-100)+"'>"+pct(hold.at(-1)-100,1)+"</b></span>"+
    "<span>交易次數（換倉） <b>"+trades+"</b></span>"+
    "<span>交易勝率 <b>"+fmt(winRate,1)+"%</b>（"+tradeRets.length+" 筆）</span>"+
    "<span>策略 Sharpe <b>"+fmt(sharpe,2)+"</b></span>"+
    "<span>策略最大回撤 <b>"+fmt(mdd,1)+"%</b></span>";
}

/* ---------- 邏輯迴歸（Python 預先訓練注入） ---------- */
function renderML(){
  const s=mainStock(), ml=s.ml;
  setChart("mlGauge",{series:[{type:"gauge",min:0,max:100,startAngle:200,endAngle:-20,
    progress:{show:true,width:16,itemStyle:{color:ml.latest_prob_up_pct>=50?upColor():downColor()}},
    axisLine:{lineStyle:{width:16}},
    axisTick:{show:false},splitLine:{show:false},
    axisLabel:{distance:-32,fontSize:10,
      color:getComputedStyle(document.body).getPropertyValue("--chart-text")},
    pointer:{show:false},
    detail:{formatter:"{value}%",fontSize:26,offsetCenter:[0,"8%"],
      color:getComputedStyle(document.body).getPropertyValue("--ink")},
    title:{offsetCenter:[0,"38%"],fontSize:12,
      color:getComputedStyle(document.body).getPropertyValue("--muted")},
    data:[{value:ml.latest_prob_up_pct,name:"明日上漲機率"}]}]});
  $("mlMetrics").innerHTML=
    "<span>測試集準確率 <b>"+fmt(ml.test_accuracy_pct,1)+"%</b>（"+ml.test_n+" 日）</span>"+
    "<span>基準準確率（永遠猜多數類） <b>"+fmt(ml.baseline_accuracy_pct,1)+"%</b></span>"+
    "<span>訓練集 <b>"+ml.train_n+" 日</b>，時間切分 70/30</span>"+
    "<span style='color:var(--muted)'>"+
    (ml.test_accuracy_pct>ml.baseline_accuracy_pct
      ?"模型在測試集略優於基準，但差距須謹慎解讀。"
      :"模型在測試集未優於基準——這正是股價方向難預測的證據，報告應誠實呈現。")+"</span>";
  const pairs=ml.feature_names.map((n,i)=>[n,ml.coefficients[i]])
    .sort((a,b)=>a[1]-b[1]);
  setChart("coefChart",{tooltip:{trigger:"axis"},
    grid:{left:118,right:36,top:16,bottom:30},
    xAxis:{type:"value",name:"係數",...axisStyle()},
    yAxis:{type:"category",data:pairs.map(p=>p[0]),...axisStyle()},
    series:[{type:"bar",name:"係數",
      data:pairs.map(p=>({value:p[1],
        itemStyle:{color:p[1]>=0?upColor():downColor()}})),
      label:{show:true,position:"right",formatter:p=>fmt(p.value,2)}}]});
  const cm=ml.confusion;
  setChart("cmChart",{tooltip:{formatter:p=>"實際"+(p.value[1]?"上漲":"下跌")+
      "、預測"+(p.value[0]?"上漲":"下跌")+"："+p.value[2]+" 日"},
    grid:{left:74,right:24,top:20,bottom:44},
    xAxis:{type:"category",data:["預測下跌","預測上漲"],name:"預測",nameLocation:"middle",
      nameGap:28,...axisStyle()},
    yAxis:{type:"category",data:["實際下跌","實際上漲"],...axisStyle()},
    visualMap:{show:false,min:0,max:Math.max(cm.tp,cm.tn,cm.fp,cm.fn),
      inRange:{color:["#efe9db","#0f4c5c"]}},
    series:[{type:"heatmap",
      data:[[0,0,cm.tn],[1,0,cm.fp],[0,1,cm.fn],[1,1,cm.tp]],
      label:{show:true,fontSize:16,formatter:p=>p.value[2]}}]});
}

/* ---------- 多代理人訊號共識（規則式，非生成式 AI） ---------- */
function agentSignals(){
  const s=mainStock(), st=s.stats, b=benchStock().stats;
  const clamp=(v,a,b)=>Math.max(a,Math.min(b,v));
  // 趨勢代理人：MA 排列與價格相對 MA60 的距離
  const trendScore=clamp(((st.ma20/st.ma60-1)*8+(st.ma60/st.ma120-1)*5+
    (st.last_close/st.ma60-1)*3),-1,1);
  // 動能代理人：RSI 距 50 與 MACD 柱正負
  const momScore=clamp((st.rsi14-50)/35+(st.macd_hist>0?0.25:-0.25),-1,1);
  // 風險代理人：波動與回撤越深越保守（分數越負）
  const riskScore=clamp(0.6-(st.ann_vol_pct-20)/45-(Math.abs(st.max_drawdown_pct)-15)/70,-1,1);
  // 相對強弱代理人：累積報酬領先基準的幅度
  const rsScore=clamp((st.cum_return_pct-b.cum_return_pct)/180,-1,1);
  const mk=(name,basis,score)=>({name,basis,score,
    verdict:score>0.18?"偏多":score<-0.18?"偏空":"中立",
    confidence:Math.round(50+Math.abs(score)*50)});
  return [mk("趨勢代理人","MA20/60/120 排列與價格乖離",trendScore),
          mk("動能代理人","RSI(14) 與 MACD 柱狀方向",momScore),
          mk("風險代理人","年化波動與最大回撤深度",riskScore),
          mk("相對強弱代理人","累積報酬 vs 基準 "+s.benchmark,rsScore)];
}
function renderAgents(){
  const agents=agentSignals();
  const consensus=agents.reduce((a,x)=>a+x.score,0)/agents.length;
  $("agentCards").innerHTML=agents.map(a=>
    '<div class="card"><div class="kpi-label">'+a.name+'</div>'+
    '<div class="kpi-value" style="color:'+(a.verdict==="偏多"?upColor():
      a.verdict==="偏空"?downColor():"var(--muted)")+'">'+a.verdict+'</div>'+
    '<div class="kpi-delta">信心度 '+a.confidence+'%（分數 '+fmt(a.score,2)+'）</div>'+
    '<div class="cap" style="margin-top:6px">依據：'+a.basis+'</div></div>').join("");
  setChart("consensusGauge",{series:[{type:"gauge",min:-100,max:100,
    startAngle:200,endAngle:-20,
    progress:{show:true,width:16,
      itemStyle:{color:consensus>=0?upColor():downColor()}},
    axisLine:{lineStyle:{width:16,color:[[0.5,downColor()],[1,upColor()]]}},
    axisTick:{show:false},splitLine:{show:false},
    axisLabel:{distance:-32,fontSize:10,
      color:getComputedStyle(document.body).getPropertyValue("--chart-text")},
    pointer:{show:true,width:4},
    detail:{formatter:v=>fmt(v,0),fontSize:26,offsetCenter:[0,"10%"],
      color:getComputedStyle(document.body).getPropertyValue("--ink")},
    title:{offsetCenter:[0,"40%"],fontSize:12,
      color:getComputedStyle(document.body).getPropertyValue("--muted")},
    data:[{value:Math.round(consensus*100),name:"共識分數（-100 空 ~ +100 多）"}]}]});
  $("consensusText").textContent="四位規則式代理人平均分數 "+fmt(consensus,2)+
    "，整體"+(consensus>0.18?"偏多":consensus<-0.18?"偏空":"中立")+
    "。信心度由指標與門檻的距離換算，非隨機產生；代理人為固定規則程式，不是生成式 AI，也不構成投資建議。";
}

/* ---------- 蒙地卡羅 GBM（模擬資料） ---------- */
function mulberry32(seed){ return function(){ seed|=0; seed=seed+0x6D2B79F5|0;
  let t=Math.imul(seed^seed>>>15,1|seed);
  t=t+Math.imul(t^t>>>7,61|t)^t;
  return ((t^t>>>14)>>>0)/4294967296; }; }
function runMonteCarlo(){
  const s=mainStock(), days=+$("mcDays").value, paths=+$("mcPaths").value;
  $("mcDaysVal").textContent=days; $("mcPathsVal").textContent=paths;
  const rets=[]; const adj=s.adj.slice(-253);
  for(let i=1;i<adj.length;i++) rets.push(Math.log(adj[i]/adj[i-1]));
  const mu=rets.reduce((a,b)=>a+b,0)/rets.length;
  const sd=Math.sqrt(rets.reduce((a,b)=>a+(b-mu)**2,0)/(rets.length-1));
  const rand=mulberry32(state.mcSeed);
  const gauss=()=>{ let u=0,v=0; while(!u)u=rand(); while(!v)v=rand();
    return Math.sqrt(-2*Math.log(u))*Math.cos(2*Math.PI*v); };
  const start=s.stats.last_close;
  const allPaths=[];
  for(let p=0;p<paths;p++){ let price=start; const path=[price];
    for(let d=0;d<days;d++){ price*=Math.exp(mu+sd*gauss()); path.push(price); }
    allPaths.push(path); }
  const pctile=q=>{ const out=[];
    for(let d=0;d<=days;d++){ const col=allPaths.map(p=>p[d]).sort((a,b)=>a-b);
      out.push(+col[Math.floor(q*(col.length-1))].toFixed(2)); } return out; };
  const x=Array.from({length:days+1},(_,i)=>i);
  const sample=allPaths.slice(0,25).map((p,i)=>({name:"路徑"+i,type:"line",
    data:p.map(v=>+v.toFixed(2)),symbol:"none",silent:true,
    lineStyle:{width:.6,color:"rgba(130,140,160,.35)"}}));
  setChart("mcChart",{tooltip:{trigger:"axis"},legend:legendStyle(),
    grid:{left:56,right:16,top:34,bottom:36},
    xAxis:{type:"category",data:x,name:"未來交易日",nameLocation:"middle",nameGap:26,...axisStyle()},
    yAxis:{scale:true,name:"模擬價格 ("+s.currency+")",...axisStyle()},
    series:[...sample,
      {name:"95 百分位",type:"line",data:pctile(.95),symbol:"none",
       lineStyle:{color:upColor(),width:1.4,type:"dashed"}},
      {name:"75 百分位",type:"line",data:pctile(.75),symbol:"none",
       lineStyle:{color:"#b8860b",width:1.2}},
      {name:"中位數",type:"line",data:pctile(.5),symbol:"none",
       lineStyle:{color:"#0f4c5c",width:2.2}},
      {name:"25 百分位",type:"line",data:pctile(.25),symbol:"none",
       lineStyle:{color:"#b8860b",width:1.2}},
      {name:"5 百分位",type:"line",data:pctile(.05),symbol:"none",
       lineStyle:{color:downColor(),width:1.4,type:"dashed"}}]});
  const finals=allPaths.map(p=>p[days]).sort((a,b)=>a-b);
  const probUp=finals.filter(v=>v>start).length/paths*100;
  $("mcMetrics").innerHTML=
    "<span>模擬期末中位數 <b>"+fmt(finals[Math.floor(paths/2)])+" "+s.currency+"</b></span>"+
    "<span>5–95 百分位區間 <b>"+fmt(finals[Math.floor(paths*.05)])+" ~ "+
      fmt(finals[Math.floor(paths*.95)])+"</b></span>"+
    "<span>模擬上漲機率 <b>"+fmt(probUp,1)+"%</b></span>"+
    "<span>參數：近 1 年日均對數報酬 "+fmt(mu*100,3)+"%、日波動 "+fmt(sd*100,2)+"%</span>";
}

/* ---------- 投資組合 ---------- */
const PF_SYMBOLS=["NVDA","AAPL","MSFT","2330","0050"];
const PF_DEFAULT=[30,20,20,20,10];
function renderPortfolioSliders(){
  $("pfSliders").innerHTML=PF_SYMBOLS.map((sym,i)=>{
    const s=bySym[sym];
    return '<div class="slider-row"><label>'+sym+" "+s.name+'</label>'+
      '<input type="range" class="pf-weight" data-i="'+i+'" min="0" max="80" value="'+
      PF_DEFAULT[i]+'"><span class="mono" id="pfVal'+i+'"></span></div>'; }).join("");
  document.querySelectorAll(".pf-weight").forEach(el=>
    el.addEventListener("input",runPortfolio));
}
function runPortfolio(){
  let weights=PF_SYMBOLS.map((_,i)=>
    +document.querySelector('.pf-weight[data-i="'+i+'"]').value);
  const total=weights.reduce((a,b)=>a+b,0)||1;
  weights=weights.map(w=>w/total);
  weights.forEach((w,i)=>$("pfVal"+i).textContent=fmt(w*100,0)+"%");
  setChart("pfDonut",{tooltip:{trigger:"item",valueFormatter:v=>fmt(v*100,1)+"%"},
    legend:{...legendStyle(),bottom:0,top:"auto"},
    series:[{type:"pie",radius:["42%","70%"],center:["50%","44%"],
      label:{formatter:"{b}",color:getComputedStyle(document.body).getPropertyValue("--chart-text")},
      data:PF_SYMBOLS.map((sym,i)=>({name:sym,value:weights[i]}))}]});
  // 共同交易日對齊（台美股日曆不同，取交集）
  const maps=PF_SYMBOLS.map(sym=>{ const s=bySym[sym], m={};
    s.dates.forEach((d,i)=>m[d]=s.adj[i]); return m; });
  const spy=bySym["SPY"], spyMap={};
  spy.dates.forEach((d,i)=>spyMap[d]=spy.adj[i]);
  const dates=Object.keys(maps[0]).filter(d=>
    maps.every(m=>d in m)&&d in spyMap).sort();
  const pfRet=[], equity=[100], spyEq=[100];
  for(let i=1;i<dates.length;i++){
    let r=0;
    PF_SYMBOLS.forEach((_,k)=>{ r+=weights[k]*(maps[k][dates[i]]/maps[k][dates[i-1]]-1); });
    pfRet.push(r);
    equity.push(equity[i-1]*(1+r));
    spyEq.push(spyEq[i-1]*(spyMap[dates[i]]/spyMap[dates[i-1]]));
  }
  setChart("pfChart",{tooltip:{trigger:"axis"},legend:legendStyle(),
    grid:{left:52,right:16,top:34,bottom:30},
    xAxis:{type:"category",data:dates,name:"日期",...axisStyle()},
    yAxis:{scale:true,name:"權益（期初=100）",...axisStyle()},
    series:[
      {name:"自訂組合",type:"line",data:equity.map(v=>+v.toFixed(2)),symbol:"none",
       lineStyle:{color:"#0f4c5c",width:2}},
      {name:"SPY 基準",type:"line",data:spyEq.map(v=>+v.toFixed(2)),symbol:"none",
       lineStyle:{color:"#b8860b",width:1.6,type:"dashed"}}]});
  const mean=pfRet.reduce((a,b)=>a+b,0)/pfRet.length;
  const sd=Math.sqrt(pfRet.reduce((a,b)=>a+(b-mean)**2,0)/(pfRet.length-1));
  const annVol=sd*Math.sqrt(252)*100;
  const sharpe=sd>0?(mean*252-DATA.meta.risk_free_rate)/(sd*Math.sqrt(252)):0;
  $("pfMetrics").innerHTML=
    "<span>組合總報酬 <b style='color:"+colorOf(equity.at(-1)-100)+"'>"+pct(equity.at(-1)-100,1)+"</b></span>"+
    "<span>SPY <b style='color:"+colorOf(spyEq.at(-1)-100)+"'>"+pct(spyEq.at(-1)-100,1)+"</b></span>"+
    "<span>年化波動 <b>"+fmt(annVol,1)+"%</b></span>"+
    "<span>Sharpe <b>"+fmt(sharpe,2)+"</b></span>"+
    "<span>最大回撤 <b>"+fmt(Math.min(...drawdowns(equity)),1)+"%</b></span>";
}

/* ---------- 即時層（失敗優雅降級） ---------- */
async function fetchJSON(url){ const r=await fetch(url);
  if(!r.ok) throw new Error(r.status); return r.json(); }
async function renderLive(){
  let okCount=0;
  try{
    const data=await fetchJSON("https://data-api.binance.vision/api/v3/ticker/24hr"+
      "?symbols="+encodeURIComponent('["BTCUSDT","ETHUSDT"]'));
    const set=(prefix,row)=>{ if(!row) return;
      $(prefix+"Price").textContent=fmt(+row.lastPrice)+" USDT";
      const ch=+row.priceChangePercent;
      $(prefix+"Change").innerHTML='24h <span style="color:'+colorOf(ch)+'">'+pct(ch)+"</span>";
      okCount++; };
    set("btc",data.find(d=>d.symbol==="BTCUSDT"));
    set("eth",data.find(d=>d.symbol==="ETHUSDT"));
  }catch(e){
    $("btcPrice").textContent="即時資料暫時無法取得";
    $("ethPrice").textContent="即時資料暫時無法取得";
    $("btcChange").textContent="快照圖表不受影響";
  }
  try{
    const fx=await fetchJSON("https://api.frankfurter.dev/v2/rates?base=USD&quotes=TWD");
    const row=Array.isArray(fx)?fx[0]:fx;
    $("fxPrice").textContent=fmt(row.rate,3)+" TWD";
    $("fxDate").textContent="參考匯率日期 "+row.date;
    okCount++;
  }catch(e){ $("fxPrice").textContent="匯率暫時無法取得"; }
  try{
    const fg=await fetchJSON("https://api.alternative.me/fng/?limit=1");
    const v=+fg.data[0].value, label=fg.data[0].value_classification;
    const zh={"Extreme Fear":"極度恐懼","Fear":"恐懼","Neutral":"中立",
      "Greed":"貪婪","Extreme Greed":"極度貪婪"}[label]||label;
    setChart("fearChart",{series:[{type:"gauge",min:0,max:100,startAngle:200,endAngle:-20,
      progress:{show:true,width:16,itemStyle:{color:v>=50?upColor():downColor()}},
      axisLine:{lineStyle:{width:16,color:[[0.25,"#1e7d46"],[0.5,"#b8860b"],[1,"#c0392b"]]}},
      axisTick:{show:false},splitLine:{show:false},
      axisLabel:{distance:-30,fontSize:10,
        color:getComputedStyle(document.body).getPropertyValue("--chart-text")},
      pointer:{show:true,width:4},
      detail:{formatter:"{value}",fontSize:26,offsetCenter:[0,"8%"],
        color:getComputedStyle(document.body).getPropertyValue("--ink")},
      title:{offsetCenter:[0,"36%"],fontSize:13,
        color:getComputedStyle(document.body).getPropertyValue("--muted")},
      data:[{value:v,name:zh+"（"+label+"）"}]}]});
    okCount++;
  }catch(e){
    setChart("fearChart",{title:{text:"即時情緒指數暫時無法取得",left:"center",top:"middle",
      textStyle:{fontSize:13,color:"#8a94a6"}}});
    $("fearSrc").textContent="即時資料：Alternative.me（本次載入失敗，已降級提示，快照不受影響）";
  }
  $("liveStatus").textContent=okCount>0
    ?"已更新 "+new Date().toLocaleTimeString("zh-TW")+"（"+okCount+"/4 來源成功）"
    :"即時 API 目前無法連線，顯示快照資料";
}

/* ---------- 互動與初始化 ---------- */
function renderAll(){
  renderHeader(); renderKpis(); renderOverview(); renderTable(); renderTreemap();
  renderDeep(); renderRisk(); runBacktest(); renderML(); renderAgents();
  runMonteCarlo(); runPortfolio();
}
function setMain(sym){
  if(!bySym[sym]) return;
  state.main=sym;
  renderKpis(); renderOverview(); renderTable(); renderTreemap();
  renderDeep(); renderRisk(); runBacktest(); renderML(); renderAgents();
  runMonteCarlo();
  document.getElementById("deep").scrollIntoView({behavior:"smooth",block:"start"});
}
document.querySelectorAll(".period-btn").forEach(btn=>
  btn.addEventListener("click",()=>{
    document.querySelectorAll(".period-btn").forEach(b=>b.classList.remove("active"));
    btn.classList.add("active");
    state.periodDays=+btn.dataset.days; renderDeep(); }));
document.querySelectorAll(".filter-btn").forEach(btn=>
  btn.addEventListener("click",()=>{
    document.querySelectorAll(".filter-btn").forEach(b=>b.classList.remove("active"));
    btn.classList.add("active");
    state.marketFilter=btn.dataset.market; renderTable(); }));
$("searchBox").addEventListener("input",e=>{
  state.search=e.target.value.trim().toLowerCase(); renderTable(); });
$("colorToggle").addEventListener("click",()=>{
  state.twColors=!state.twColors;
  $("colorToggle").textContent=state.twColors
    ?"漲跌色：台股慣例（紅漲綠跌）":"漲跌色：美股慣例（綠漲紅跌）";
  renderAll(); });
$("themeToggle").addEventListener("click",()=>{
  state.dark=!state.dark;
  document.body.classList.toggle("dark",state.dark);
  $("themeToggle").textContent=state.dark?"淺色模式":"深色模式";
  renderAll(); renderLive(); });
["fastMa","slowMa","feeBps"].forEach(id=>$(id).addEventListener("input",runBacktest));
["mcDays","mcPaths"].forEach(id=>$(id).addEventListener("input",runMonteCarlo));
$("mcRerun").addEventListener("click",()=>{ state.mcSeed+=1; runMonteCarlo(); });
renderPortfolioSliders();
renderAll();
renderLive();
</script>
</body>
</html>
'''


# ============================================================
# 範本格式輸出：output/ 四張圖 + dashboard_data.json/.js
# ============================================================
def aligned_main_benchmark(stocks_by_symbol):
    """主標的與基準以共同交易日對齊（對齊範本 inner join 作法）。"""
    main = stocks_by_symbol[TICKER]
    bench = stocks_by_symbol[BENCHMARK]
    bench_adj = dict(zip(bench["dates"], bench["adj"]))
    rows = [(d, main["close"][i], main["adj"][i], bench_adj[d],
             main["open"][i], main["high"][i], main["low"][i],
             main["volume"][i])
            for i, d in enumerate(main["dates"]) if d in bench_adj]
    return main, bench, rows


def template_stats(stocks_by_symbol):
    """範本 stats 8 項（鍵名與範本一致）+ Sharpe / RSI / Beta。"""
    main, bench, rows = aligned_main_benchmark(stocks_by_symbol)
    adj = np.array([r[2] for r in rows])
    bm_adj = np.array([r[3] for r in rows])
    rets = adj[1:] / adj[:-1] - 1
    bm_rets = bm_adj[1:] / bm_adj[:-1] - 1
    peak = np.maximum.accumulate(adj)
    st = main["stats"]
    return {
        "Last close": st["last_close"],
        "Total return (%)": round(float((adj[-1] / adj[0] - 1) * 100), 2),
        "Benchmark return (%)": round(float((bm_adj[-1] / bm_adj[0] - 1) * 100), 2),
        "Mean daily return (%)": round(float(rets.mean() * 100), 4),
        "Up days (%)": round(float((rets > 0).mean() * 100), 1),
        "Best day (%)": round(float(rets.max() * 100), 2),
        "Worst day (%)": round(float(rets.min() * 100), 2),
        "Annual volatility (%)": round(float(rets.std(ddof=1) * np.sqrt(252) * 100), 2),
        "Max drawdown (%)": round(float((adj / peak - 1).min() * 100), 2),
        "Sharpe ratio": st["sharpe"],
        "RSI (14)": st["rsi14"],
        "Beta vs benchmark": st["beta"],
    }, rows


def write_template_outputs(stocks_by_symbol, data, out_dir, html):
    """產生 output/fig1~4.png、dashboard.html、dashboard_data.json/.js。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    os.makedirs(out_dir, exist_ok=True)
    main = stocks_by_symbol[TICKER]
    stats, rows = template_stats(stocks_by_symbol)
    dates = [r[0] for r in rows]
    x = np.arange(len(dates))
    close = np.array([r[1] for r in rows], dtype=float)
    adj = np.array([r[2] for r in rows], dtype=float)
    bm_adj = np.array([r[3] for r in rows], dtype=float)
    rets = adj[1:] / adj[:-1] - 1
    bm_rets = bm_adj[1:] / bm_adj[:-1] - 1

    def style_ax(ax, title, ylabel):
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.25)
        ticks = np.linspace(0, len(dates) - 1, 7).astype(int)
        ax.set_xticks(ticks)
        ax.set_xticklabels([dates[i] for i in ticks], rotation=30, ha="left",
                           fontsize=8)

    plt.rcParams["figure.figsize"] = (10, 4)
    # fig1：收盤價 + MA20/60（走勢用 Close）
    ma20 = np.convolve(close, np.ones(20) / 20, mode="valid")
    ma60 = np.convolve(close, np.ones(60) / 60, mode="valid")
    fig, ax = plt.subplots()
    ax.plot(x, close, label="Close", lw=1.4, color="#16233a")
    ax.plot(x[19:], ma20, label="MA20", lw=1.2, color="#b8860b")
    ax.plot(x[59:], ma60, label="MA60", lw=1.2, color="#0f4c5c")
    style_ax(ax, f"{TICKER} Close with MA20 / MA60", "Price (USD)")
    ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, "fig1_price.png"), dpi=150)
    plt.close(fig)
    # fig2：日報酬分布（報酬用 Adj Close）
    fig, ax = plt.subplots()
    ax.hist(rets * 100, bins=60, color="#0f4c5c", edgecolor="white", lw=0.3)
    ax.axvline(0, color="black", lw=1)
    ax.axvline(rets.mean() * 100, color="#c0392b", ls="--",
               label=f"Mean {rets.mean() * 100:.3f}%")
    ax.set_title(f"{TICKER} Daily Return Distribution (Adj Close)")
    ax.set_xlabel("Daily return (%)"); ax.set_ylabel("Days")
    ax.grid(alpha=0.25); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, "fig2_hist.png"), dpi=150)
    plt.close(fig)
    # fig3：累積報酬 vs 基準
    cum = np.concatenate([[0], np.cumprod(1 + rets) - 1]) * 100
    bm_cum = np.concatenate([[0], np.cumprod(1 + bm_rets) - 1]) * 100
    fig, ax = plt.subplots()
    ax.plot(x, cum, label=TICKER, lw=1.8, color="#0f4c5c")
    ax.plot(x, bm_cum, label=BENCHMARK, lw=1.4, ls="--", color="#b8860b")
    ax.axhline(0, color="gray", lw=0.8)
    style_ax(ax, f"Cumulative Return: {TICKER} vs {BENCHMARK}", "%")
    ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, "fig3_cum.png"), dpi=150)
    plt.close(fig)
    # fig4 自選：20 日滾動波動 + 回撤（雙面板）
    vol20 = np.array([rets[i - 19:i + 1].std(ddof=1) * np.sqrt(252) * 100
                      if i >= 19 else np.nan for i in range(len(rets))])
    dd = (adj / np.maximum.accumulate(adj) - 1) * 100
    fig, axes = plt.subplots(2, 1, figsize=(10, 5.2), sharex=True)
    axes[0].plot(x[1:], vol20, color="#c0392b", lw=1.3)
    axes[0].set_title(f"{TICKER} 20-day Rolling Volatility and Drawdown")
    axes[0].set_ylabel("Volatility (%)"); axes[0].grid(alpha=0.25)
    axes[1].fill_between(x, dd, 0, color="#1e7d46", alpha=0.35)
    axes[1].plot(x, dd, color="#1e7d46", lw=1.1)
    style_ax(axes[1], "", "Drawdown (%)")
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, "fig4_custom.png"), dpi=150)
    plt.close(fig)

    # dashboard_data.json / .js（window.DASH，格式對齊範本）
    ma_s = [None] * 19 + [round(float(v), 2) for v in ma20]
    ma_l = [None] * 59 + [round(float(v), 2) for v in ma60]
    records = {
        "meta": {"ticker": TICKER, "benchmark": BENCHMARK,
                 "source": main["source"], "start": dates[0], "end": dates[-1],
                 "student": STUDENT_ID, "student_name": STUDENT_NAME},
        "stats": stats,
        "bars": [
            {"t": rows[i][0], "o": rows[i][4], "h": rows[i][5], "l": rows[i][6],
             "c": rows[i][1], "v": rows[i][7],
             "ret": round(float(rets[i - 1]), 6) if i > 0 else 0.0,
             "cum": round(float(cum[i] / 100), 6),
             "bm_cum": round(float(bm_cum[i] / 100), 6),
             "ma_s": ma_s[i], "ma_l": ma_l[i]}
            for i in range(len(rows))
        ],
    }
    with open(os.path.join(out_dir, "dashboard_data.json"), "w",
              encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False)
    with open(os.path.join(out_dir, "dashboard_data.js"), "w",
              encoding="utf-8") as f:
        f.write("window.DASH = " + json.dumps(records, ensure_ascii=False) + ";")
    with open(os.path.join(out_dir, "dashboard.html"), "w",
              encoding="utf-8") as f:
        f.write(html)
    return stats, rows


ECHARTS_CDN_URLS = [
    "https://cdn.jsdelivr.net/npm/echarts@5.5.0/dist/echarts.min.js",
    "https://unpkg.com/echarts@5.5.0/dist/echarts.min.js",
    "https://cdnjs.cloudflare.com/ajax/libs/echarts/5.5.0/echarts.min.js",
]


def echarts_script_tag():
    """建置時下載 ECharts 並內嵌進 HTML，讓繳交檔離線開啟圖表也不空白。

    依序嘗試多個 CDN 鏡像；全部下載失敗（無網路等）才退回 CDN
    <script> 標籤並印警告，此時開啟 HTML 需要網路才能顯示圖表。
    """
    last_exc = None
    for url in ECHARTS_CDN_URLS:
        try:
            resp = requests.get(url, headers=HEADERS, timeout=30)
            resp.raise_for_status()
            js = resp.text
            if len(js) < 200_000 or "echarts" not in js:
                raise ValueError(f"下載內容異常（{len(js)} bytes）")
            # 避免 JS 字串中的 </script> 提前結束 script 區塊
            js = js.replace("</script", "<\\/script")
            print(f"ECharts 已內嵌（{len(js) / 1024:.0f} KB，來源 {url}，"
                  "離線可開）")
            return ("<script>/* Apache ECharts 5.5.0 (Apache-2.0)，"
                    "建置時自 CDN 下載並內嵌，離線開啟圖表仍可顯示 */\n"
                    + js + "\n</script>")
        except Exception as exc:
            last_exc = exc
            print(f"  ECharts 下載失敗（{url}）：{exc}")
    print(f"警告：ECharts 全部 CDN 下載失敗（{last_exc}），退回 CDN 載入，"
          "開啟 HTML 時需要網路才能顯示圖表")
    return f'<script src="{ECHARTS_CDN_URLS[0]}"></script>'


# ============================================================
# 主程式
# ============================================================
def main():
    base = os.path.dirname(os.path.abspath(__file__))
    stocks, failed = [], []
    for symbol, name, market, sector, benchmark, is_bench in UNIVERSE:
        try:
            rows, source = fetch_stock(symbol, market)
            rows = [r for r in rows if r[0] >= START]
            if len(rows) < 120:
                raise ValueError(f"資料筆數過少：{len(rows)}")
            stocks.append({
                "symbol": symbol, "name": name, "market": market,
                "sector": sector, "benchmark": benchmark,
                "is_benchmark": is_bench,
                "currency": "TWD" if market == "TW" else "USD",
                "source": source,
                "dates": [r[0] for r in rows],
                "open": [round(r[1], 2) for r in rows],
                "high": [round(r[2], 2) for r in rows],
                "low": [round(r[3], 2) for r in rows],
                "close": [round(r[4], 2) for r in rows],
                "volume": [int(r[5]) for r in rows],
                "adj": [round(r[6], 4) for r in rows],
            })
            print(f"{symbol:6s} {name:12s} {rows[0][0]} ~ {rows[-1][0]}"
                  f"  {len(rows)} 筆  來源：{source}")
        except Exception as exc:
            failed.append(symbol)
            print(f"{symbol:6s} 抓取失敗：{exc}")

    by_symbol = {s["symbol"]: s for s in stocks}
    if TICKER not in by_symbol or BENCHMARK not in by_symbol:
        raise SystemExit("主標的或基準抓取失敗，無法產生儀表板")

    bench_adj_by_date = {sym: dict(zip(by_symbol[sym]["dates"],
                                       by_symbol[sym]["adj"]))
                         for sym in ("SPY", "0050") if sym in by_symbol}
    for s in stocks:
        s["stats"] = compute_stats(s, bench_adj_by_date)
        # 基準同期報酬（共同交易日起訖）
        bench = bench_adj_by_date.get(s["benchmark"], {})
        common = [d for d in s["dates"] if d in bench]
        s["stats"]["benchmark_return_pct"] = round(
            (bench[common[-1]] / bench[common[0]] - 1) * 100, 2) if common else None
        s["ml"] = train_logistic_regression(s)
        print(f"{s['symbol']:6s} 累積 {s['stats']['cum_return_pct']:+8.2f}%  "
              f"Sharpe {s['stats']['sharpe']:+.3f}  RSI {s['stats']['rsi14']}  "
              f"ML 測試準確率 {s['ml']['test_accuracy_pct']}%"
              f"（基準 {s['ml']['baseline_accuracy_pct']}%）")

    data = {
        "meta": {
            "student_id": STUDENT_ID, "student_name": STUDENT_NAME,
            "default_ticker": TICKER, "default_benchmark": BENCHMARK,
            "start": START,
            "data_as_of": by_symbol[TICKER]["dates"][-1],
            "generated_at": datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M") + " (Asia/Taipei)",
            "risk_free_rate": RISK_FREE_RATE,
            "source": "Yahoo Finance（yfinance 或 chart API）；報酬用 Adj Close，"
                      "走勢用 Close；即時層：Binance / Frankfurter / Alternative.me",
            "failed_symbols": failed,
        },
        "stocks": stocks,
        "correlation": correlation_matrix(by_symbol),
    }
    data_json = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    html = (TEMPLATE
            .replace("__ECHARTS_SCRIPT__", echarts_script_tag())
            .replace("__DATA_JSON__", data_json))

    with open(os.path.join(base, "data.json"), "w", encoding="utf-8") as f:
        f.write(data_json)
    for fname in ("index.html", "dashboard.html"):
        with open(os.path.join(base, fname), "w", encoding="utf-8") as f:
            f.write(html)
    stats, rows = write_template_outputs(
        by_symbol, data, os.path.join(base, "output"), html)

    print("\n範本 stats（主標的 vs 基準）：")
    for k, v in stats.items():
        print(f"  {k}: {v}")
    # 驗證（對齊範本步驟 7 的三項檢查）
    adj = [r[2] for r in rows]
    print("\n驗證：")
    print("V1 last close   :", rows[-1][1], "| dashboard:", stats["Last close"])
    manual = adj[10] / adj[9] - 1
    print(f"V2 {rows[10][0]} return: {manual:.6f}")
    print("V3 total return :",
          round((adj[-1] / adj[0] - 1) * 100, 2),
          "% | dashboard:", stats["Total return (%)"], "%")
    print(f"\n完成：index.html / dashboard.html / data.json / output/ "
          f"（{len(stocks)} 檔成功，失敗：{failed or '無'}）")


if __name__ == "__main__":
    main()
