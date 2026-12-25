# FTSE Signal Dashboard

For learning only. Not financial advice. Signals are experimental and often wrong.

Each run builds docs/index.html: a dashboard with a BUY / SELL / HOLD signal for each stock,
the model's confidence, the reasons behind it, recent headlines, and a scorecard of how
often past calls were right. Phone alerts via ntfy are optional.

## Quick test (fake data, no setup)
    pip install -r requirements.txt
    OFFLINE_DEMO=1 python lab.py        (Windows PowerShell: $env:OFFLINE_DEMO=1; python lab.py)
Open docs/index.html in your browser.

## Real run on your computer
    python lab.py
Run it once a day after 4:30pm UK time. Optional alerts: set NTFY_TOPIC to your ntfy topic name first.

## Run free in the cloud (GitHub)
1. Create a GitHub repo and upload these files (keep the .github folder).
2. Optional alerts: Settings > Secrets and variables > Actions > New secret: NTFY_TOPIC.
3. Settings > Pages: deploy from branch main, folder /docs. That gives you a dashboard link.
4. Actions tab > "Daily FTSE lab" > Run workflow to test. It then runs every weekday evening.

## Tweaks (top of lab.py)
TICKERS, HORIZON (days ahead), BUY_ABOVE / SELL_BELOW (how confident before a signal).
