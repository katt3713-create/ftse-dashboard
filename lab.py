"""FTSE signal dashboard. Experimental and for learning only. Not financial advice.

Run:  python lab.py          -> writes docs/index.html
Optional: set NTFY_TOPIC for phone alerts. Set OFFLINE_DEMO=1 to test with fake data.
"""
import csv
import datetime as dt
import html
import os

import numpy as np
import pandas as pd
import requests
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# ---------------- settings you can change ----------------
TICKERS = ["SHEL.L", "AZN.L", "HSBA.L", "ULVR.L", "BP.L",
           "GSK.L", "RIO.L", "BARC.L", "LLOY.L", "VOD.L"]
HORIZON = 3          # predict direction over the next N trading days
BUY_ABOVE = 0.60     # chance of going up needed for BUY
SELL_BELOW = 0.40    # chance of going up below which it says SELL
NTFY_TOPIC = os.environ.get("NTFY_TOPIC", "")
OFFLINE = os.environ.get("OFFLINE_DEMO") == "1"
# ----------------------------------------------------------

LOG_FILE = "predictions.csv"
OUT_DIR = "docs"

LABELS = {"r1": "Yesterday's move", "r5": "Last 5 days", "r10": "Last 10 days",
          "trend": "10-day vs 50-day average", "rsi": "RSI (momentum gauge, 0-100)",
          "vol": "Recent volatility"}
POS = {"beat", "beats", "surge", "surges", "rise", "rises", "gain", "gains", "profit",
       "growth", "upgrade", "record", "strong", "win", "wins", "boost", "rally", "up"}
NEG = {"miss", "misses", "fall", "falls", "drop", "drops", "loss", "losses", "cut", "cuts",
       "downgrade", "weak", "warning", "warns", "probe", "fine", "slump", "plunge", "down"}


def load_prices(ticker):
    if OFFLINE:
        rng = np.random.default_rng(abs(hash(ticker)) % 2**32)
        idx = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=750)
        return pd.Series(1000 * np.exp(np.cumsum(rng.normal(0.0002, 0.015, len(idx)))), index=idx)
    import yfinance as yf
    df = yf.download(ticker, period="3y", auto_adjust=True, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df["Close"].dropna()


def headline_sentiment(ticker):
    """Crude news tone from -1 to 1 based on words in recent headlines."""
    if OFFLINE:
        return 0.0, []
    try:
        import yfinance as yf
        items = yf.Ticker(ticker).news or []
    except Exception:
        return 0.0, []
    titles = []
    for it in items[:10]:
        t = it.get("title") or (it.get("content") or {}).get("title")
        if t:
            titles.append(t)
    score = 0
    for t in titles:
        words = set(w.strip(".,:;!?'\"").lower() for w in t.split())
        score += len(words & POS) - len(words & NEG)
    return float(np.clip(score / max(len(titles), 1), -1, 1)), titles[:3]


def make_features(close):
    r1 = close.pct_change()
    delta = close.diff()
    up = delta.clip(lower=0).rolling(14).mean()
    down = (-delta.clip(upper=0)).rolling(14).mean()
    return pd.DataFrame({
        "r1": r1,
        "r5": close.pct_change(5),
        "r10": close.pct_change(10),
        "trend": close.rolling(10).mean() / close.rolling(50).mean() - 1,
        "rsi": 100 - 100 / (1 + up / down),
        "vol": r1.rolling(10).std(),
    })


def predict(close):
    """Retrain on all data so far. Returns chance of up, past-test accuracy, and the reasons."""
    X = make_features(close)
    y = (close.shift(-HORIZON) > close).astype(int)
    known = X.dropna().join(y.rename("y"))
    known = known[close.shift(-HORIZON).reindex(known.index).notna()]
    cut = int(len(known) * 0.8)
    cols = list(X.columns)
    model = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=500))
    model.fit(known[cols][:cut], known["y"][:cut])
    holdout = float((model.predict(known[cols][cut:]) == known["y"][cut:]).mean())
    model.fit(known[cols], known["y"])
    latest = X.dropna().iloc[[-1]]
    coefs = model.steps[-1][1].coef_[0]
    z = model.steps[0][1].transform(latest)[0]
    return (float(model.predict_proba(latest)[0, 1]), holdout,
            dict(zip(cols, coefs * z)), latest.iloc[0].to_dict(), dict(zip(cols, coefs)))


def fmt_value(key, v):
    return f"{v:.0f}" if key == "rsi" else f"{v * 100:+.1f}%" if key != "vol" else f"{v * 100:.1f}%"


def reasons(contrib, raw, sent):
    out = []
    for k in sorted(contrib, key=lambda k: -abs(contrib[k]))[:3]:
        out.append((LABELS[k], fmt_value(k, raw[k]), contrib[k] > 0))
    if abs(sent) >= 0.2:
        out.append(("News tone", "positive" if sent > 0 else "negative", sent > 0))
    return out


def read_log():
    if not os.path.exists(LOG_FILE):
        return []
    with open(LOG_FILE, newline="") as f:
        return list(csv.DictReader(f))


def append_log(rows):
    new = not os.path.exists(LOG_FILE)
    with open(LOG_FILE, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["date", "ticker", "price", "prob_up", "signal"])
        if new:
            w.writeheader()
        w.writerows(rows)


def live_accuracy(log, prices):
    """Compare past predictions with what really happened HORIZON days later."""
    stats = {"all": [0, 0], "BUY": [0, 0], "SELL": [0, 0]}
    for r in log:
        close = prices.get(r["ticker"])
        d = pd.Timestamp(r["date"])
        if close is None or d not in close.index:
            continue
        i = close.index.get_loc(d)
        if i + HORIZON >= len(close):
            continue
        went_up = close.iloc[i + HORIZON] > float(r["price"])
        stats["all"][1] += 1
        stats["all"][0] += int(went_up == (float(r["prob_up"]) > 0.5))
        if r["signal"] in ("BUY", "SELL"):
            s = stats[r["signal"]]
            s[1] += 1
            s[0] += int(went_up == (r["signal"] == "BUY"))
    return stats


def notify(title, msg):
    print(f"NOTIFY: {title} - {msg}")
    if NTFY_TOPIC and not OFFLINE:
        try:
            requests.post(f"https://ntfy.sh/{NTFY_TOPIC}", data=msg.encode("utf-8"),
                          headers={"Title": title}, timeout=15)
        except Exception as e:
            print("Notification failed:", e)


def strength(p):
    d = abs(p - 0.5)
    return "Strong" if d >= 0.2 else "Moderate" if d >= 0.1 else "Weak"


def card(r):
    sig = r["signal"]
    chance = r["prob"] * 100
    why = "".join(
        f'<li class="{"up" if up else "down"}">{"&#9650;" if up else "&#9660;"} '
        f'<b>{html.escape(lab)}</b>: {html.escape(val)} &rarr; points {"up" if up else "down"}</li>'
        for lab, val, up in r["why"])
    news = "".join(f"<li>{html.escape(t)}</li>" for t in r["titles"]) or "<li>No headlines found</li>"
    return f"""<section class="card {sig}">
<div class="top"><h3>{r['ticker'].replace('.L', '')}</h3><span class="badge">{sig}</span></div>
<p class="big">{chance:.0f}% chance up over {HORIZON} days <span class="muted">({strength(r['prob'])} lean)</span></p>
<p class="muted">Price {r['price']:.0f}p &middot; Model past-test accuracy {r['holdout'] * 100:.0f}%</p>
<p><b>Why:</b></p><ul>{why}</ul>
<details><summary>Recent headlines</summary><ul>{news}</ul></details>
</section>"""


def write_dashboard(rows, stats, importance, updated):
    def pct(s):
        return f"{s[0] / s[1] * 100:.0f}% ({s[0]} of {s[1]})" if s[1] else "not enough data yet"

    order = {"BUY": 0, "SELL": 1, "HOLD": 2}
    cards = "".join(card(r) for r in sorted(rows, key=lambda r: (order[r["signal"]], -abs(r["prob"] - 0.5))))
    imp = "".join(
        f"<tr><td>{LABELS[k]}</td><td><div class='bar' style='width:{v / max(importance.values()) * 100:.0f}%'></div></td></tr>"
        for k, v in sorted(importance.items(), key=lambda kv: -kv[1]))
    page = f"""<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>FTSE Signal Dashboard</title>
<style>
:root{{--bg:#fff;--fg:#111;--mut:#6b7280;--card:#f6f7f9;--buy:#16a34a;--sell:#dc2626;--hold:#9ca3af}}
@media(prefers-color-scheme:dark){{:root{{--bg:#111418;--fg:#eee;--mut:#9ca3af;--card:#1c2128}}}}
body{{font-family:system-ui,sans-serif;background:var(--bg);color:var(--fg);max-width:760px;margin:0 auto;padding:16px}}
.muted{{color:var(--mut);font-size:.9em}}.card{{background:var(--card);border-radius:12px;padding:14px;margin:14px 0;border-left:6px solid var(--hold)}}
.card.BUY{{border-color:var(--buy)}}.card.SELL{{border-color:var(--sell)}}
.top{{display:flex;justify-content:space-between;align-items:center}}.top h3{{margin:0}}
.badge{{font-weight:700;padding:3px 10px;border-radius:99px;background:var(--hold);color:#fff}}
.BUY .badge{{background:var(--buy)}}.SELL .badge{{background:var(--sell)}}
.big{{font-size:1.15em;font-weight:600;margin:8px 0 2px}}ul{{padding-left:18px}}
li.up{{color:var(--buy)}}li.down{{color:var(--sell)}}li.up b,li.down b{{color:var(--fg)}}
.bar{{height:10px;background:#2563eb;border-radius:5px}}td{{padding:4px 8px 4px 0}}
</style></head><body>
<h1>FTSE Signal Dashboard</h1>
<p class="muted">Experimental, for learning. Not financial advice. Updated {updated}.</p>
<h2>Signals</h2>
<p class="muted">BUY = model thinks &gt;{BUY_ABOVE * 100:.0f}% chance of rising. SELL = &lt;{SELL_BELOW * 100:.0f}%. HOLD = no clear lean. The percentage is the model's guess, not a guarantee.</p>
{cards}
<h2>Scorecard: has it actually been right?</h2>
<p>All up/down calls: <b>{pct(stats['all'])}</b><br>BUY calls that rose: <b>{pct(stats['BUY'])}</b><br>SELL calls that fell: <b>{pct(stats['SELL'])}</b></p>
<p class="muted">About 50% is what coin-flipping gives. Don't trust the signals until this is clearly and consistently above that.</p>
<h2>What the model pays attention to</h2>
<table>{imp}</table>
<p class="muted">Longer bar = that clue moves the prediction more, averaged across all stocks.</p>
<h2>How to read this</h2>
<ul>
<li><b>RSI</b>: above ~70 often means a stock has run up fast; below ~30, fallen fast. The model learns whether that has meant a bounce or a continuation.</li>
<li><b>10-day vs 50-day average</b>: positive means recent prices are above the longer-term average (an uptrend).</li>
<li><b>Volatility</b>: how jumpy the price has been. Jumpy stocks are harder to predict.</li>
<li><b>&#9650;/&#9660; reasons</b>: which clues pushed the prediction up or down today. The model finds patterns in history, so a reason can look backwards (e.g. a fall pointing up, because dips have tended to bounce).</li>
<li><b>Past-test accuracy</b>: how often it was right on older data it hadn't seen. Near 50% means little real skill.</li>
</ul>
</body></html>"""
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "index.html"), "w", encoding="utf-8") as f:
        f.write(page)


def main():
    log = read_log()
    prev = {}
    for r in log:
        prev[r["ticker"]] = r["signal"]
    seen = {(r["date"], r["ticker"]) for r in log}
    prices, rows, new_log = {}, [], []
    importance = {k: 0.0 for k in LABELS}
    last_date = None

    for t in TICKERS:
        try:
            close = load_prices(t)
            prob, holdout, contrib, raw, coefs = predict(close)
        except Exception as e:
            print(f"Skipping {t}: {e}")
            continue
        prices[t] = close
        sent, titles = headline_sentiment(t)
        prob = float(np.clip(prob + 0.05 * sent, 0, 1))
        sig = "BUY" if prob > BUY_ABOVE else "SELL" if prob < SELL_BELOW else "HOLD"
        last_date = close.index[-1].strftime("%Y-%m-%d")
        for k, v in coefs.items():
            importance[k] += abs(v)
        row = {"ticker": t, "price": float(close.iloc[-1]), "prob": prob, "signal": sig,
               "holdout": holdout, "titles": titles, "why": reasons(contrib, raw, sent)}
        rows.append(row)
        if (last_date, t) not in seen:
            new_log.append({"date": last_date, "ticker": t, "price": f"{row['price']:.2f}",
                            "prob_up": f"{prob:.4f}", "signal": sig})
            if sig != "HOLD" and prev.get(t) != sig:
                top = row["why"][0] if row["why"] else None
                reason = f" Main clue: {top[0]} {top[1]}." if top else ""
                notify(f"{sig}: {t.replace('.L', '')}",
                       f"{prob * 100:.0f}% chance up over {HORIZON} days.{reason} Your call.")

    if not rows:
        print("No data - nothing to do.")
        return
    append_log(new_log)
    stats = live_accuracy(read_log(), prices)
    write_dashboard(rows, stats, importance, dt.datetime.now().strftime("%d %b %Y %H:%M"))
    print(f"Done. Dashboard: {OUT_DIR}/index.html")


if __name__ == "__main__":
    main()
