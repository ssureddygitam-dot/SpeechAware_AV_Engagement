"""Run every stage in order in one shared namespace (same as running the notebook top to bottom).

Usage inside Google Colab (GPU runtime):
    !python run_pipeline.py                 # all stages
    !python run_pipeline.py --until 6G      # stop after a given stage
    !python run_pipeline.py --list          # list the stages

Each stage caches its outputs on Google Drive and writes a done-marker, so a rerun skips finished work.
"""
import argparse, glob, os, re, runpy, sys

HERE = os.path.dirname(os.path.abspath(__file__))
STAGES = sorted(glob.glob(os.path.join(HERE, 'src', 'stage_*.py')))


def key(p):
    m = re.match(r'stage_(\d+)([a-z]?)_', os.path.basename(p))
    return int(m.group(1)), m.group(2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--list', action='store_true', help='list stages and exit')
    ap.add_argument('--until', default=None, help='last stage to run, e.g. 9C')
    args = ap.parse_args()
    stages = sorted(STAGES, key=key)
    if args.list:
        for p in stages:
            print(os.path.basename(p))
        return
    ns = {'__name__': '__main__'}
    for p in stages:
        tag = '%d%s' % key(p)
        print(f'\n===== {os.path.basename(p)} =====', flush=True)
        code = open(p, encoding='utf-8').read()
        exec(compile(code, p, 'exec'), ns)
        if args.until and tag.upper() == args.until.upper():
            break


if __name__ == '__main__':
    main()
