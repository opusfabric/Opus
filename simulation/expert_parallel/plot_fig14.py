#!/usr/bin/env python3
"""Validate fresh EP comparisons and assemble the paper's four-panel Figure 14."""
import argparse
import csv
import json
import math
import re
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'simulation/reconfig_backend/examples/helpers'))
from result_artifacts import digest


def locations(root, size):
    stem = 'large_scale_ep_' + ('8gpu_256' if size == 256 else '32gpu_512') + '_all2allv_topk_context'
    return root / (stem + '_reconfig_full_bw_eps'), [root / stem, root / stem.replace('large_scale_ep_', 'large_scale_ep_scaleout_')]


def comparison(root, size):
    final, sources = locations(root, size)
    path = final / 'results/eps_vs_opus_diverged_max.csv'
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    expected = set()
    for key, source in zip(['original', 'scaleout'], sources):
        cfg = json.loads((source / 'config.json').read_text())
        for ep in cfg['ep_sizes']:
            for ns in cfg['reconfig_latencies_ns']:
                label = f'{ns // 1000000}ms' if ns >= 1000000 and ns % 1000000 == 0 else f'{ns // 1000}us' if ns % 1000 == 0 else f'{ns}ns'
                expected.add((key, ep, label))
    actual = set()
    for row in rows:
        key = (row['source'], int(row['ep_size']), row['latency_label'])
        if key in expected:
            for field in ['eps_ms', 'opus_diverge_ms']:
                if not math.isfinite(float(row[field])) or float(row[field]) <= 0:
                    raise RuntimeError(f'Incomplete {field} in {path}')
            actual.add(key)
    if actual != expected:
        raise RuntimeError(f'Incomplete Figure 14 {size}-GPU sweep: missing {expected - actual}')
    return path, [r for r in rows if (r['source'], int(r['ep_size']), r['latency_label']) in expected], sources


def mark(root, size):
    path, _, sources = comparison(root, size)
    logs = set()
    for source in sources:
        cfg = json.loads((source / 'config.json').read_text())
        with (source / 'results/summary.csv').open() as stream:
            rows = list(csv.DictReader(stream))
        for row in rows:
            if int(row['ep_size']) in cfg['ep_sizes'] and int(row['reconfig_time_ns']) in cfg['reconfig_latencies_ns']:
                if row['status'] != 'ok':
                    raise RuntimeError(f'Failed EP run: {row}')
                logs.add(Path(row['output_path']))
    baseline_summary = path.parent / 'summary.csv'
    with baseline_summary.open() as stream:
        for row in csv.DictReader(stream):
            if row['variant'] == 'eps_constrained_baseline':
                logs.add(Path(row['output_path']))
    for log in logs:
        with log.open() as stream:
            ranks = {int(m.group(1)) for line in stream if (m := re.search(r'sys\[(\d+)\] finished', line))}
        if ranks != set(range(size)):
            raise RuntimeError(f'Incomplete EP log {log}: {len(ranks)}/{size} ranks')
    files = [path, baseline_summary, *(source / 'config.json' for source in sources), *(source / 'results/summary.csv' for source in sources)]
    (root / f'{size}.complete.json').write_text(json.dumps({str(p.relative_to(root)): digest(p) for p in files}, indent=2))


def validated(root, size):
    record = json.loads((root / f'{size}.complete.json').read_text())
    if any(digest(root / name) != checksum for name, checksum in record.items()):
        raise RuntimeError(f'{size}-GPU results changed; rerun run_ep.sh {size}')
    return comparison(root, size)[1]


def plot(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    output = root / 'fig14.pdf'
    output.unlink(missing_ok=True)
    data = [validated(root, size) for size in [256, 512]]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout='constrained')
    for index, (size, rows) in enumerate(zip([256, 512], data)):
        for column, (source, title) in enumerate([('original', 'EP + TP + DP'), ('scaleout', 'EP + DP')]):
            ax = axes[index, column]
            selected = [r for r in rows if r['source'] == source]
            eps = sorted({int(r['ep_size']) for r in selected})
            lookup = {(int(r['ep_size']), r['latency_label']): r for r in selected}
            labels = sorted({r['latency_label'] for r in selected}, key=lambda s: float(s[:-2]) * (1000 if s.endswith('ms') else 1))
            ax.plot(eps, [float(lookup[ep, labels[0]]['eps_ms']) / 1000 for ep in eps], marker='^', label='EPS')
            for label in labels:
                ax.plot(eps, [float(lookup[ep, label]['opus_diverge_ms']) / 1000 for ep in eps], marker='o', label=f'Opus {label}')
            ax.set(xscale='log', yscale='log', xlabel='EP degree', ylabel='Step latency (s)', title=f'{size} GPUs, {title}')
            ax.set_xticks(eps, labels=[str(ep) for ep in eps])
            ax.grid(True, which='both', alpha=.25)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside upper center', ncol=3)
    fig.savefig(output)
    plt.close(fig)
    print(f'Wrote {output}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT / 'simulation/reconfig_backend/examples')
    parser.add_argument('--mark', type=int, choices=[256, 512])
    args = parser.parse_args()
    mark(args.root, args.mark) if args.mark else plot(args.root)
