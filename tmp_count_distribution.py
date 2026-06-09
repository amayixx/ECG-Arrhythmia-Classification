from pathlib import Path
import wfdb
from collections import Counter

raw = Path('data/raw')
counts = Counter()
healthy = 0
unhealthy = 0
for p in sorted(raw.glob('*.atr')):
    rec = p.stem
    try:
        ann = wfdb.rdann(str(raw / rec), 'atr')
    except Exception:
        continue
    syms = list(ann.symbol)
    counts.update(syms)
    healthy += sum(1 for s in syms if s == 'N')
    unhealthy += sum(1 for s in syms if s != 'N')

print('healthy_beats', healthy)
print('unhealthy_beats', unhealthy)
print('total_beats', healthy + unhealthy)
print('healthy_pct', round(healthy / (healthy + unhealthy) * 100, 2))
print('unhealthy_pct', round(unhealthy / (healthy + unhealthy) * 100, 2))
print('top_symbols', counts.most_common(10))
