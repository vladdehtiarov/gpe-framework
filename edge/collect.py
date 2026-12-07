"""
Collect the output of the benchmark firmware and turn it into the results table.

Three commands:

  capture   read the serial port (or a saved log), keep complete runs, write
            <stem>.log        the lines as received
            <stem>_calls.csv  one row per timed call, with git SHA and board name
            <stem>_runs.csv   one row per run and method: stack, independent timer, log header
  sizes     flash and static RAM per method from the ELF symbol table of a build
  summary   the table: median, p95, p99 per method and board, with flash, RAM and stack

    python -m edge.collect capture --port /dev/cu.usbmodem1101 --board esp32s3-supermini --runs 5
    python -m edge.collect sizes --elf build/gpe_edge_bench.elf --nm xtensa-esp32s3-elf-nm \
        --board esp32s3-supermini --out edge/results/esp32s3-supermini_sizes.json
    python -m edge.collect summary edge/results/<stem> --sizes esp32s3-supermini=<sizes>.json

Numbers from board `host` come from the Mac and are a sanity check of the pipeline; the
summary says so above the table.

Author: Vladyslav Dehtiarov
"""

import argparse
import csv
import json
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional

import numpy as np

METHODS = ('nop', 'predict', 'compiled', 'online', 'shap', 'axp')
CALL_FIELDS = ['git_sha', 'board', 'run', 'method', 'instance', 'rep', 'cycles', 'ok', 'literals']
RUN_FIELDS = ['git_sha', 'board', 'run', 'method', 'stack_bytes', 'wall_us', 'calls',
              'counter', 'counter_hz', 'counter_bits', 'instances', 'reps', 'model_depth', 'nodes',
              'features', 'classes', 'background', 'fw_git']

REPO = Path(__file__).resolve().parents[1]


@dataclass
class Run:
    """One complete pass of the firmware over all methods."""
    number: int
    meta: Dict[str, str]
    calls: List[tuple] = field(default_factory=list)  # (method, instance, rep, cycles, ok, literals)
    stack: Dict[str, int] = field(default_factory=dict)
    wall: Dict[str, tuple] = field(default_factory=dict)  # method -> (wall_us, calls)


def parse_runs(lines: Iterable[str]) -> Iterator[Run]:
    """
    Yield the runs that have both a begin and a matching end line.

    Anything else is ignored: boot messages, a run cut off by connecting in the middle,
    malformed lines. A new begin line drops an unfinished run.
    """
    current: Optional[Run] = None
    for raw in lines:
        line = raw.strip()
        if line.startswith('# begin run='):
            fields = dict(part.split('=', 1) for part in line[2:].split() if '=' in part)
            current = Run(number=int(fields['run']), meta=fields)
        elif line.startswith('# end run='):
            if current is not None and int(line.split('=')[1]) == current.number:
                yield current
            current = None
        elif current is None:
            continue
        elif line.startswith('R,'):
            parts = line.split(',')
            if len(parts) == 8 and parts[2] in METHODS:
                try:
                    current.calls.append((parts[2], int(parts[3]), int(parts[4]), int(parts[5]),
                                          int(parts[6]), int(parts[7])))
                except ValueError:
                    pass
        elif line.startswith('S,'):
            parts = line.split(',')
            if len(parts) == 4 and parts[2] in METHODS:
                try:
                    current.stack[parts[2]] = int(parts[3])
                except ValueError:
                    pass
        elif line.startswith('T,'):
            parts = line.split(',')
            if len(parts) == 5 and parts[2] in METHODS:
                try:
                    current.wall[parts[2]] = (int(parts[3]), int(parts[4]))
                except ValueError:
                    pass


def git_sha() -> str:
    """Short SHA of the repository this script is in; '-dirty' when files are modified."""
    try:
        sha = subprocess.run(['git', 'rev-parse', '--short=10', 'HEAD'], capture_output=True, text=True,
                             cwd=REPO, check=True).stdout.strip()
        dirty = subprocess.run(['git', 'status', '--porcelain'], capture_output=True, text=True,
                               cwd=REPO, check=True).stdout.strip()
        return sha + ('-dirty' if dirty else '')
    except (OSError, subprocess.CalledProcessError):
        return 'unknown'


def serial_lines(port: str, baud: int, timeout: float) -> Iterator[str]:
    try:
        import serial
    except ImportError:
        raise SystemExit("pyserial is needed to read the port: pip install pyserial")
    deadline = time.time() + timeout
    with serial.Serial(port, baud, timeout=1) as dev:
        while time.time() < deadline:
            data = dev.readline()
            if data:
                yield data.decode('utf-8', errors='replace')


def write_capture(runs: List[Run], raw: List[str], stem: Path, board: str, sha: str) -> List[Path]:
    stem.parent.mkdir(parents=True, exist_ok=True)
    log = Path(f'{stem}.log')
    log.write_text(f'# collect: git={sha} board={board}\n' + ''.join(raw))
    calls = Path(f'{stem}_calls.csv')
    with calls.open('w', newline='') as fh:
        writer = csv.writer(fh)
        writer.writerow(CALL_FIELDS)
        for i, run in enumerate(runs):
            for call in run.calls:
                writer.writerow([sha, board, i, *call])
    summary = Path(f'{stem}_runs.csv')
    with summary.open('w', newline='') as fh:
        writer = csv.writer(fh)
        writer.writerow(RUN_FIELDS)
        for i, run in enumerate(runs):
            m = run.meta
            for method in METHODS:
                if method not in run.stack and method not in run.wall:
                    continue
                wall, n = run.wall.get(method, ('', ''))
                writer.writerow([sha, board, i, method, run.stack.get(method, ''), wall, n,
                                 m.get('counter', ''), m.get('counter_hz', ''), m.get('counter_bits', ''),
                                 m.get('instances', ''), m.get('reps', ''), m.get('model_depth', ''),
                                 m.get('nodes', ''), m.get('features', ''), m.get('classes', ''),
                                 m.get('background', ''), m.get('git', '')])
    return [log, calls, summary]


def cmd_capture(args) -> int:
    sha = args.git_sha or git_sha()
    if args.from_file:
        raw = Path(args.from_file).read_text(errors='replace').splitlines(keepends=True)
        runs = list(parse_runs(raw))
    else:
        raw, runs = [], []
        for line in serial_lines(args.port, args.baud, args.timeout):
            raw.append(line)
            if line.startswith('# end run='):
                runs = list(parse_runs(raw))
                print(f'complete runs: {len(runs)}/{args.runs}', file=sys.stderr)
                if len(runs) >= args.runs:
                    break
    runs = runs[:args.runs] if args.runs else runs
    if not runs:
        print('no complete run found: nothing written', file=sys.stderr)
        return 1
    if len(runs) < args.runs and not args.from_file:
        print(f'only {len(runs)} complete runs before the timeout', file=sys.stderr)
    for run in runs:
        if run.meta.get('board') != args.board:
            print(f"warning: firmware says board={run.meta.get('board')}, you said {args.board}", file=sys.stderr)
        fw = run.meta.get('git', 'unknown')
        if fw != 'unknown' and not sha.startswith(fw.replace('-dirty', '')):
            print(f'warning: firmware built from {fw}, the tree is at {sha}', file=sys.stderr)
        break
    stem = Path(args.out_dir) / f"{args.board}_{sha}_{time.strftime('%Y%m%d-%H%M%S')}"
    for path in write_capture(runs, raw, stem, args.board, sha):
        print(path)
    return 0


# ---- sizes ----

_GROUPS = {
    # symbol prefix -> (kind, group); first match wins
    'gpe_tree_predict': ('code', 'predict'),
    'gpe_tree_': ('code', 'walk'),
    'gpe_compiled_': ('code', 'compiled'),
    'gpe_online_': ('code', 'online'),
    'gpe_shap_': ('code', 'shap'),
    'gpe_axp_': ('code', 'axp'),
    'gpe_node_cover': ('data', 'shap'),
    'gpe_leaf_value': ('data', 'shap'),
    'gpe_leaf_masks': ('data', 'compiled'),
    'gpe_node_': ('data', 'tree'),
    'gpe_leaf_class': ('data', 'tree'),
    'gpe_model': ('data', 'tree'),
    'gpe_bg_': ('data', 'online'),
    'gpe_background': ('data', 'online'),
    'bench_shap_ws': ('ram', 'shap'),
    'bench_phi': ('ram', 'shap'),
}
_METHOD_PARTS = {
    'predict': ['predict', 'tree'],
    'compiled': ['walk', 'compiled', 'tree'],
    'online': ['walk', 'online', 'tree'],
    'shap': ['shap', 'tree'],
    'axp': ['walk', 'axp', 'tree'],
}


def parse_nm(text: str) -> List[tuple]:
    """(name, type letter, size) for each sized symbol of `nm -S` output (GNU or Mach-O style)."""
    symbols = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) != 4:
            continue
        try:
            size = int(parts[1], 16)
        except ValueError:
            continue
        name = parts[3].split('.')[0]  # constprop, isra, part and lto suffixes
        if name.startswith('_') and name[1:].startswith(('gpe_', 'bench_')):
            name = name[1:]
        symbols.append((name, parts[2], size))
    return symbols


def attribute_sizes(symbols: List[tuple]) -> dict:
    """
    Group the symbols of the library and the benchmark by method.

    Code and const data count to Flash, writable data and bss of the workspace to RAM.
    Test vectors (gpe_test_*) and the result buffers of bench.c are listed separately
    because they exist for the measurement, not for the method.
    """
    parts: Dict[str, Dict[str, int]] = {'code': {}, 'data': {}, 'ram': {}}
    excluded = {'test_data_bytes': 0, 'bench_ram_bytes': 0, 'rule_hash_bytes': 0}
    seen = set()
    for name, kind_letter, size in symbols:
        if (name, size) in seen:  # aliases show up twice
            continue
        seen.add((name, size))
        if name.startswith('gpe_test_'):
            excluded['test_data_bytes'] += size
        elif name.startswith('gpe_rule_'):
            excluded['rule_hash_bytes'] += size
        elif name.startswith('bench_') and name not in ('bench_shap_ws', 'bench_phi'):
            if kind_letter in 'bBdD':
                excluded['bench_ram_bytes'] += size
        else:
            for prefix, (kind, group) in _GROUPS.items():
                if name.startswith(prefix):
                    parts[kind][group] = parts[kind].get(group, 0) + size
                    break
    methods = {}
    for method, groups in _METHOD_PARTS.items():
        code = sum(parts['code'].get(g, 0) for g in groups)
        const = sum(parts['data'].get(g, 0) for g in groups)
        ram = parts['ram'].get(method, 0)
        methods[method] = {'flash_bytes': code + const, 'code_bytes': code, 'const_bytes': const,
                           'ram_static_bytes': ram}
    return {'methods': methods, 'excluded': excluded}


def parse_size_output(text: str) -> Optional[dict]:
    """text, data and bss from `size` in the default (Berkeley) format."""
    for line in text.splitlines()[1:]:
        parts = line.split()
        if len(parts) >= 3 and all(p.isdigit() for p in parts[:3]):
            return {'text': int(parts[0]), 'data': int(parts[1]), 'bss': int(parts[2])}
    return None


def cmd_sizes(args) -> int:
    nm = subprocess.run([args.nm, '-S', '--defined-only', args.elf], capture_output=True, text=True)
    if nm.returncode != 0:
        print(nm.stderr, file=sys.stderr)
        return 1
    result = attribute_sizes(parse_nm(nm.stdout))
    result.update(board=args.board, elf=str(args.elf), image=None,
                  note='Flash = code and const data of the symbols a method uses; symbol sizes, '
                       'so code the compiler inlined into another function counts there')
    if args.size:
        done = subprocess.run([args.size, args.elf], capture_output=True, text=True)
        result['image'] = parse_size_output(done.stdout)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2) + '\n')
    print(args.out)
    return 0


# ---- summary ----

def _read_csv(path: Path) -> List[dict]:
    with path.open(newline='') as fh:
        return list(csv.DictReader(fh))


def _normalize_stem(path: str) -> Path:
    """Accept the stem or any of the three files written for it."""
    for suffix in ('_calls.csv', '_runs.csv', '.log'):
        if path.endswith(suffix):
            return Path(path[:-len(suffix)])
    return Path(path)


def summarize(stems: List[Path], sizes: Dict[str, dict]) -> str:
    out: List[str] = []
    stems = list(dict.fromkeys(_normalize_stem(str(s)) for s in stems))
    boards: Dict[str, dict] = {}
    for index, stem in enumerate(stems):
        calls = _read_csv(Path(f'{stem}_calls.csv'))
        runs = _read_csv(Path(f'{stem}_runs.csv'))
        for row in calls + runs:  # separate captures all count runs from 0
            row['run'] = f"{index}:{row['run']}"
        board = calls[0]['board']
        boards.setdefault(board, {'calls': [], 'runs': []})
        boards[board]['calls'] += calls
        boards[board]['runs'] += runs

    for board, data in boards.items():
        meta = data['runs'][0]
        hz = float(meta['counter_hz'])
        n_runs = len({r['run'] for r in data['runs']})
        shas = sorted({r['git_sha'] for r in data['runs']})
        out.append(f'### {board}')
        if board == 'host':
            out.append('**Host run on the Mac: a check of the pipeline, not an Edge measurement.**')
        out.append(f"Counter {meta['counter']} at {hz / 1e6:g} MHz ({meta['counter_bits']} bits), "
                   f"{n_runs} runs, {meta['instances']} instances x {meta['reps']} calls per run, "
                   f"tree depth {meta['model_depth']}, {meta['nodes']} nodes, {meta['features']} features, "
                   f"{meta['background']} background rows; git {', '.join(shas)}.")
        out.append('')
        out.append('| Method | Cycles, median of all calls [IQR of the run medians] | us, median | us, p95 | us, p99 | '
                   'First call us, median | Flash, KiB | Static RAM, B | Stack above an empty call, B | '
                   'Matches reference, % | Literals, median |')
        out.append('|---|---|---|---|---|---|---|---|---|---|---|')

        by_run: Dict[str, Dict[str, List[dict]]] = {}
        for c in data['calls']:
            by_run.setdefault(c['run'], {}).setdefault(c['method'], []).append(c)
        stack: Dict[str, Dict[str, int]] = {}
        for r in data['runs']:
            if r['stack_bytes'] not in ('', '-1'):
                stack.setdefault(r['method'], {})[r['run']] = int(r['stack_bytes'])

        for method in METHODS:
            if not any(method in methods for methods in by_run.values()):
                continue
            hot_medians, hot_all, first_all, ok_all, lits_all = [], [], [], [], []
            for run, methods in by_run.items():
                nop = [int(c['cycles']) for c in by_run[run].get('nop', []) if int(c['rep']) > 0]
                floor = float(np.median(nop)) if nop else 0.0
                rows = methods.get(method, [])
                hot = [max(int(c['cycles']) - floor, 0.0) for c in rows if int(c['rep']) > 0]
                first = [max(int(c['cycles']) - floor, 0.0) for c in rows if int(c['rep']) == 0]
                if method == 'nop':
                    hot = [int(c['cycles']) for c in rows if int(c['rep']) > 0]
                    first = [int(c['cycles']) for c in rows if int(c['rep']) == 0]
                if hot:
                    hot_medians.append(float(np.median(hot)))
                hot_all += hot
                first_all += first
                ok_all += [int(c['ok']) for c in rows if int(c['ok']) >= 0]
                lits_all += [int(c['literals']) for c in rows]
            if not hot_all:
                continue
            q1, q3 = np.percentile(hot_medians, [25, 75])
            us = lambda ticks: ticks / hz * 1e6  # noqa: E731
            p50, p95, p99 = np.percentile(hot_all, [50, 95, 99])

            stack_net = '-'
            if method in stack and 'nop' in stack:
                diffs = [stack[method][r] - stack['nop'][r] for r in stack[method] if r in stack['nop']]
                if diffs:
                    stack_net = str(max(int(np.median(diffs)), 0))
            info = sizes.get(board, {}).get('methods', {}).get(method)
            flash = f"{info['flash_bytes'] / 1024:.2f}" if info else 'n/a'
            ram = str(info['ram_static_bytes']) if info else 'n/a'
            match = f'{100 * np.mean([o == 1 for o in ok_all]):.2f}' if ok_all and method != 'nop' else '-'
            lits = str(int(np.median(lits_all))) if method in ('compiled', 'online', 'axp') else '-'
            label = 'empty call (counter cost, subtracted)' if method == 'nop' else method
            out.append(f'| {label} | {p50:.0f} [{q1:.0f}-{q3:.0f}] | {us(p50):.2f} | {us(p95):.2f} | {us(p99):.2f} | '
                       f'{us(float(np.median(first_all))) if first_all else float("nan"):.2f} | {flash} | {ram} | '
                       f'{stack_net} | {match} | {lits} |')
        out.append('')
        out.append('Cycles are counter ticks of the first line, net of the empty call except in its own row; '
                   'the median and the percentiles pool the calls of all runs, the bracket is the '
                   'interquartile range of the per-run medians. "Matches reference": rule hash equals the Python value; '
                   'TreeSHAP within 1e-4 of shap. Flash and RAM are symbol sizes of the method plus the tree '
                   'it needs; test vectors and result buffers are not counted. Stack is the painted-stack '
                   'figure minus the same figure for an empty call.')
        out.append('')
    return '\n'.join(out)


def cmd_summary(args) -> int:
    sizes = {}
    for item in args.sizes or []:
        board, path = item.split('=', 1)
        sizes[board] = json.loads(Path(path).read_text())
    text = summarize([Path(s) for s in args.stems], sizes)
    if args.out:
        Path(args.out).write_text(text + '\n')
        print(args.out)
    else:
        print(text)
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    sub = parser.add_subparsers(dest='command', required=True)

    cap = sub.add_parser('capture', help='read the serial port and store the runs')
    cap.add_argument('--port')
    cap.add_argument('--from-file', help='parse a saved log instead of opening a port')
    cap.add_argument('--baud', type=int, default=115200, help='ignored by USB CDC ports')
    cap.add_argument('--board', required=True, help='e.g. esp32s3-supermini, rpi-pico-rp2040')
    cap.add_argument('--runs', type=int, default=5)
    cap.add_argument('--timeout', type=float, default=1800, help='seconds')
    cap.add_argument('--out-dir', default=str(REPO / 'edge' / 'results'))
    cap.add_argument('--git-sha', help='override the SHA of this repository')
    cap.set_defaults(func=cmd_capture)

    siz = sub.add_parser('sizes', help='flash and static RAM per method from an ELF file')
    siz.add_argument('--elf', required=True)
    siz.add_argument('--nm', default='arm-none-eabi-nm')
    siz.add_argument('--size', default=None, help='the size tool of the same toolchain, for image totals')
    siz.add_argument('--board', required=True)
    siz.add_argument('--out', required=True)
    siz.set_defaults(func=cmd_sizes)

    summ = sub.add_parser('summary', help='table from captured runs')
    summ.add_argument('stems', nargs='+', help='path prefix of <stem>_calls.csv and <stem>_runs.csv')
    summ.add_argument('--sizes', nargs='*', help='board=sizes.json')
    summ.add_argument('--out')
    summ.set_defaults(func=cmd_summary)

    args = parser.parse_args(argv)
    if args.command == 'capture' and not args.port and not args.from_file:
        parser.error('capture needs --port or --from-file')
    return args.func(args)


if __name__ == '__main__':
    raise SystemExit(main())
