# Kinora Engine

用代码做短片的引擎：逆光剪影小人、光影和道具、按拍编曲和音效、字幕、出片、质检。不用出图模型，没有按次收费的接口。

A code-only engine for short films: backlit silhouette puppets, lighting, beat-synced synthesized music and sound effects, subtitles, rendering and automatic quality checks.

它本身不含任何一种做法，要配合风格包使用。风格包的安装脚本会自动下载它，放在 `~/.kinora/engine`，所有风格包共用一份。

- 需要 Python 3.13 和 ffmpeg，Python 库由风格包安装。
- 已在 macOS 和 Linux 上跑通，Windows 没有试过。
- 这里是从主仓库自动导出的副本，不含旁白合成、三维和地图部分。

## 授权

MIT，见 LICENSE。可以自由使用、修改和商用，保留署名即可。
