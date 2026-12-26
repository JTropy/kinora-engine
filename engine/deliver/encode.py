"""把逐帧画面和混好的声音编码成 MP4（H.264 + AAC）。"""
import os
import subprocess as sp
from pathlib import Path


class Encoder:
    def __init__(self, out, audio, width=1280, height=720, fps=30, crf=16, preset='veryfast', threads=4, clip=None):
        """clip=(起秒, 秒数) 时只取声音的这一段，并重新编码，保证和画面对齐。"""
        self.out = Path(out)
        self.out.parent.mkdir(parents=True, exist_ok=True)
        self.tmp = self.out.with_name('.' + self.out.stem + '.part' + self.out.suffix)
        audio = Path(audio)
        cmd = ['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{width}x{height}', '-r', str(fps),
               '-i', '-', *(['-ss', f'{clip[0]:.6f}', '-t', f'{clip[1]:.6f}'] if clip else []), '-i', str(audio), '-map', '0:v', '-map', '1:a', '-c:v', 'libx264', '-threads', str(threads),
               '-preset', preset, '-crf', str(crf), '-pix_fmt', 'yuv420p',
               '-c:a', 'copy' if audio.suffix == '.m4a' and not clip else 'aac', '-b:a', '160k', '-movflags', 'faststart', str(self.tmp)]
        self.proc = sp.Popen(cmd, stdin=sp.PIPE)

    def write(self, frame):
        self.proc.stdin.write(frame.tobytes())

    def __enter__(self):
        return self

    def __exit__(self, kind, value, tb):
        self.proc.stdin.close()
        status = self.proc.wait()
        if kind is None and status == 0:
            os.replace(self.tmp, self.out)
        else:
            self.tmp.unlink(missing_ok=True)
            if kind is None:
                raise RuntimeError(f'ffmpeg 编码失败，退出码 {status}')
        return False
