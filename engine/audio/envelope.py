"""人声响度包络，驱动口型（按音量开合，不是音素级口型）。"""
import subprocess as sp

import numpy as np


def loudness(path, rate=12000, fps=30):
    """每帧一个 0~1 的响度值。"""
    data = sp.check_output(['ffmpeg', '-v', 'error', '-i', str(path), '-vn', '-f', 's16le', '-ac', '1', '-ar', str(rate), '-'])
    hop = rate // fps
    v = np.frombuffer(data, '<i2').astype(float)[:len(data) // (2 * hop) * hop].reshape(-1, hop)
    return np.clip((np.sqrt((v * v).mean(1)) - 550) / 4300, 0, 1)
