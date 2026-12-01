from datetime import datetime
import csv
import json
from pathlib import Path
import re
import statistics

started = datetime.fromisoformat(Path("gpu-step0-time.txt").read_text().strip().replace(",", ".")).replace(tzinfo=None)
match = re.search(r"^(\d\d:\d\d:\d\d\.\d+) .*Started async saving checkpoint", Path("gpu-tuned-training.log").read_text(), re.M)
assert match, "Optimizer phase has not finished"
clock = datetime.strptime(match.group(1), "%H:%M:%S.%f").time()
finished = datetime.combine(started.date(), clock)
rows = []
with Path("gpu-utilization.csv").open() as stream:
    reader = csv.reader(stream)
    next(reader)
    for ts, util, mem_rate, mem_used, watts in reader:
        timestamp = datetime.strptime(ts.strip(), "%Y/%m/%d %H:%M:%S.%f")
        if started <= timestamp < finished:
            rows.append((int(util.split()[0]), int(mem_used.split()[0]), float(watts.split()[0])))
assert rows
util, memory, watts = map(list, zip(*rows))
data = {
    "sample_interval_s": 1, "period": "First logged optimizer update until checkpoint save start",
    "start_local": started.isoformat(), "end_local": finished.isoformat(),
    "samples": len(rows), "mean_gpu_utilization_percent": statistics.fmean(util),
    "median_gpu_utilization_percent": statistics.median(util),
    "min_gpu_utilization_percent": min(util),
    "samples_at_least_90_percent": sum(v >= 90 for v in util),
    "peak_used_memory_mib": max(memory), "mean_power_w": statistics.fmean(watts),
}
Path("gpu-summary.json").write_text(json.dumps(data,indent=2)+"\n")
print(json.dumps(data), flush=True)
