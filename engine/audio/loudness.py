"""响度测量（EBU R128），用 FFmpeg 量，不改声音。"""
import re
import subprocess as sp


def measure(path, start=None, seconds=None):
    """返回 (整体响度 LUFS, 真峰值 dBTP)。"""
    clip = (['-ss', str(start)] if start is not None else []) + (['-t', str(seconds)] if seconds is not None else [])
    log = sp.run(['ffmpeg', '-hide_banner', '-nostats', *clip, '-i', str(path), '-map', '0:a:0', '-af', 'ebur128=peak=true',
                  '-f', 'null', '-'], capture_output=True, text=True, check=True).stderr
    return read(log)


def read(log):
    tail = log[log.rindex('Summary:'):]
    return (float(re.search(r'I:\s+(-?[\d.]+|-inf) LUFS', tail)[1]), float(re.search(r'Peak:\s+(-?[\d.]+|-inf) dBFS', tail)[1]))
