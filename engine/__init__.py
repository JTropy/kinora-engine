"""Kinora 引擎：全项目只有这一份代码。用法见 python -m engine --help。"""
import os
from pathlib import Path

# 作品根目录：styles、assets、productions、takes 和 out 都在它下面。平时就是仓库本身；
# 风格包自己不带引擎，用环境变量 KINORA_ROOT 指到包的目录，几个包共用一份引擎。
ROOT = Path(os.environ.get('KINORA_ROOT') or Path(__file__).resolve().parents[1]).resolve()

API = 1   # 风格包认这个数：包用到的引擎接口有不兼容的改动时加一
