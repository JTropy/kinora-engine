"""Kinora 引擎（公开版）命令行。平时由风格包里的 kit.py 调用，不用直接敲。

  python -m engine render <编号> [--range 12-20]
  python -m engine sample <编号> --stills 3,20 --range 12-22
  python -m engine score <编号>
  python -m engine qa <编号> [--only 字幕停留]
"""
import argparse
import sys


def seconds_range(v):
    a, b = v.split('-')
    return float(a), float(b)


def main(argv=None):
    p = argparse.ArgumentParser(prog='python -m engine')
    sub = p.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('render', help='出片')
    r.add_argument('pid')
    r.add_argument('--range', type=seconds_range, help='只出这一段，例如 12-20（秒）')
    s = sub.add_parser('sample', help='出小样，或登记用户对小样的认可')
    s.add_argument('pid')
    s.add_argument('--stills', type=lambda v: [float(x) for x in v.split(',')])
    s.add_argument('--range', type=seconds_range)
    s.add_argument('--music', type=lambda v: v.split(','), help='几版配乐的混音文件名，逗号分隔')
    s.add_argument('--pick', metavar='MU编号')
    s.add_argument('--approve', metavar='原话', help='用户明确同意后才能登记')
    c = sub.add_parser('score', help='合成配乐和音效')
    c.add_argument('pid')
    q = sub.add_parser('qa', help='质检')
    q.add_argument('pid')
    q.add_argument('--only', type=lambda v: v.split(','))
    a = p.parse_args(argv)
    if a.cmd == 'render':
        from engine.build import render
        render(a.pid, span=a.range)
    elif a.cmd == 'sample':
        from engine import sample
        return sample.main(a.pid, a.stills, a.range, a.approve, a.music, a.pick)
    elif a.cmd == 'score':
        from engine.audio import audible, song
        from engine.production import Production
        prod = Production(a.pid)
        audible.place(prod)
        print(song.build(prod))
    else:
        from engine.qa import run
        return run.main(a.pid, a.only)


if __name__ == '__main__':
    sys.exit(main() or 0)
