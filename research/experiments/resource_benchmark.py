import csv
import time
from pathlib import Path
import numpy as np
import psutil

OUT = Path(__file__).resolve().parent.parent / 'results'
OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(42)
process = psutil.Process()
rows = []
for size in (128, 256, 512):
    a = rng.random((size, size), dtype=np.float32)
    b = rng.random((size, size), dtype=np.float32)
    for _ in range(10):
        c = a @ b
    for run in range(1, 6):
        timings = []
        rss_before = process.memory_info().rss / 2**20
        cpu_before = sum(process.cpu_times()[:2])
        start = time.perf_counter()
        for _ in range(100):
            t = time.perf_counter()
            c = a @ b
            timings.append((time.perf_counter()-t)*1000)
        elapsed = time.perf_counter()-start
        cpu = (sum(process.cpu_times()[:2])-cpu_before)/elapsed*100
        row = dict(matrix_size=size, run=run, operations=100, mean_ms=np.mean(timings), p95_ms=np.percentile(timings,95), std_ms=np.std(timings,ddof=1), operations_per_second=100/elapsed, process_cpu_percent=cpu, rss_before_mib=rss_before, rss_after_mib=process.memory_info().rss/2**20)
        rows.append(row)
        print(row)
with (OUT/'synthetic_resource_metrics.csv').open('w',newline='',encoding='utf-8') as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]))
    writer.writeheader(); writer.writerows(rows)
print('Saved:', OUT/'synthetic_resource_metrics.csv')
