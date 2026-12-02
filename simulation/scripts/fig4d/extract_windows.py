#!/usr/bin/env python3
"""Extract rail phase windows using Section 3.2 of arXiv:2602.12521v3.

For each collective occurrence, start=max(participant starts), end=max(ends).
Pair Send/Recv by endpoints, tag and occurrence. Exclude intra-node TP; merge
consecutive communication operations of the same parallelism into phases per
rail. A window is min(next phase starts)-max(previous phase ends). Pool all
rails, retain signed gaps (overlap is reported, never silently discarded).
The STG generator uses DP-fast rank order: rank=stage*DP*TP+rail*DP+replica.
"""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import re

import numpy as np


def rail(rank, dp, tp):
    return (rank // dp) % tp


def extract(log, groups, dp, tp, pp):
    streams = defaultdict(list)
    finished = set()
    with Path(log).open() as source:
        for line in source:
            if match := re.search(r'sys\[(\d+)\] finished,', line):
                finished.add(int(match.group(1)))
            if not line.startswith('OPUS_COMM '):
                continue
            _, rank, node, start, end, kind, group, src, dst, tag, size = line.split()
            rank, node, start, end, src, dst, tag, size = map(int, [rank, node, start, end, src, dst, tag, size])
            if end < start:
                raise ValueError('Communication end precedes its start')
            identity = ('C', group, node) if kind == 'C' else ('P', src, dst, tag)
            streams[identity, rank].append((start, end, node, size, kind))
    if finished != set(range(dp * tp * pp)):
        raise ValueError(f'Incomplete simulation: {len(finished)}/{dp * tp * pp} ranks finished')
    if not streams:
        raise ValueError('No OPUS_COMM records. Rebuild the simulator, enable tracing and rerun.')
    occurrences = defaultdict(dict)
    for (identity, rank), events in streams.items():
        if identity[0] == "C" and len(events) != 1:
            raise ValueError(f"Duplicate completed collective record: {identity}, rank {rank}")
        for ordinal, event in enumerate(sorted(events)):
            occurrences[identity, ordinal][rank] = event
    rails = defaultdict(list)
    for (identity, ordinal), participants in occurrences.items():
        if identity[0] == 'C':
            members = set(groups[identity[1]])
            if set(participants) != members:
                raise ValueError(f'Incomplete collective {identity}, occurrence {ordinal}')
            if len(members) <= 1:
                continue
            rail_ids = {rail(r, dp, tp) for r in members}
            stages = {r // (dp * tp) for r in members}
            if len(stages) != 1:
                raise ValueError('Unexpected collective spanning pipeline stages')
            if len(rail_ids) != 1:
                # TP groups are intra-node and have one DP replica index.
                if len({r % dp for r in members}) != 1:
                    raise ValueError('Unsupported collective mapping (expected DP or TP)')
                continue
            kind = 'DP'
        else:
            _, src, dst, _ = identity
            if set(participants) != {src, dst} or {e[4] for e in participants.values()} != {'S', 'R'}:
                raise ValueError(f'Incomplete Send/Recv pair {identity}, occurrence {ordinal}')
            rail_ids = {rail(src, dp, tp), rail(dst, dp, tp)}
            if len(rail_ids) != 1:
                raise ValueError('PP endpoints are on different rails')
            kind = 'PP'
        if len({e[3] for e in participants.values()}) != 1:
            raise ValueError(f'Participant payload mismatch for {identity}')
        start = max(e[0] for e in participants.values())
        end = max(e[1] for e in participants.values())
        rails[next(iter(rail_ids))].append((start, end, kind))
    windows = []
    for rail_id, events in sorted(rails.items()):
        phases = []
        for start, end, kind in sorted(events):
            if phases and phases[-1][2] == kind:
                phases[-1][1] = max(phases[-1][1], end)
            else:
                phases.append([start, end, kind])
        for previous, current in zip(phases, phases[1:]):
            windows.append(dict(rail=rail_id, previous=previous[2], following=current[2],
                                previous_end_ns=previous[1], next_start_ns=current[0],
                                window_ms=(current[0] - previous[1]) / 1e6))
    if not windows or set(rails) != set(range(tp)):
        raise ValueError('Missing rail transitions; cannot report pooled window statistics')
    return windows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case_dir', type=Path)
    for dim in ['dp', 'tp', 'pp']:
        parser.add_argument('--' + dim, required=True, type=int)
    args = parser.parse_args()
    windows = extract(args.case_dir / 'debug_no_provision.txt',
                      json.loads((args.case_dir / 'workload.json').read_text()), args.dp, args.tp, args.pp)
    with (args.case_dir / 'windows.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(windows[0]))
        writer.writeheader(); writer.writerows(windows)
    values = np.array([r['window_ms'] for r in windows])
    stats = dict(gpus=args.dp * args.tp * args.pp, dp=args.dp, rails=args.tp, count=len(values),
                 mean_ms=float(values.mean()), p5_ms=float(np.percentile(values, 5)),
                 p50_ms=float(np.percentile(values, 50)), p95_ms=float(np.percentile(values, 95)),
                 overlapping_transitions=int((values < 0).sum()))
    (args.case_dir / 'window_statistics.json').write_text(json.dumps(stats, indent=2) + '\n')
    print(json.dumps(stats, indent=2))


if __name__ == '__main__':
    main()
