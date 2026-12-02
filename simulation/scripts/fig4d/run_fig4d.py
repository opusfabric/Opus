#!/usr/bin/env python3
"""Run Figure 4(d) with B200 settings and pool DP/PP windows over all rails.

Defaults: TP=32 PP=4 DP_SWEEP='16 32 64 128' BATCH=15360 NS=96 SEQ_LEN=4096.
These environment variables, plus MB, may be overridden for smaller checks.
"""
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
BACKEND = ROOT / 'simulation/reconfig_backend'
EXAMPLES = BACKEND / 'examples'


def main():
    env = os.environ.copy()
    for key, value in dict(TP='32', PP='4', BATCH='15360', MB='-1', NS='96', SEQ_LEN='4096').items():
        env.setdefault(key, value)
    env.update(PYTHON=sys.executable, OPUS_SKIP_LEGACY_BUILD='1', MIXED_PRECISION='0',
               EP='1', SCALE_OUT_SWEEPS='50', SCALE_UP_BW='1800')
    output = EXAMPLES / 'fig4d_window_statistics.csv'
    output.unlink(missing_ok=True)
    subprocess.run([ROOT / 'simulation/scripts/build_backends.sh'], env=env, check=True)
    rows = []
    for dp in env.get('DP_SWEEP', '16 32 64 128').split():
        env['DP'] = dp
        # This existing generator sets B200's 1250 TFLOPS and 8000 GB/s memory bandwidth.
        subprocess.run([BACKEND / 'run_stg_exp_fg_pp_GB200.sh'], env=env, check=True)
        case = EXAMPLES / (f"gb200_stg_dp{dp}_pp{env['PP']}_tp{env['TP']}_batch_{env['BATCH']}"
                           f"_mb{env['MB']}_{env['NS']}stack_seq{env['SEQ_LEN']}_50BW")
        subprocess.run([sys.executable, EXAMPLES / 'helpers/run_helper.py', case,
                        '--reconfig-times', '0', '--output', 'execution.txt'], env=env, check=True)
        subprocess.run([sys.executable, Path(__file__).with_name('extract_windows.py'), case,
                        '--dp', dp, '--tp', env['TP'], '--pp', env['PP']], check=True)
        rows.append(json.loads((case / 'window_statistics.json').read_text()))
    with output.open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f'Wrote {output}')


if __name__ == '__main__':
    main()
