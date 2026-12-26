"""配音工具箱。

Kinora 的配音只经过这里。每家配音服务是一个供应商适配器（providers/ 下一个模块），
都实现同一个接口 base.Provider：把“音色 + 一句话 + 表演提示”变成一次请求，合成出音频和逐字时间戳。

- 片子的工程只写音色资产编号（VO…），不写哪家服务。音色资产（assets/VO…/asset.json）里写明
  它属于哪家服务（provider）、用哪个模型、在那家的音色 ID。换服务就是换一个音色资产，
  片子的剧本、镜头脚本和混音都不用改。
- 合成结果存进录音库 takes/<服务>/<请求指纹>.wav，旁边的 .json 记下请求、逐字时间戳和来历。
  相同的请求直接取库里的，不重复付费。每次付费合成都记进用量账本 takes/用量.jsonl。
- 每部片的录音锁 productions/<编号>/录音.json 写明每句用的是库里哪一条，出片只认锁里的录音，
  不会因为改了适配器就悄悄重录。

- 只用 providers 里登记过的服务。没有、也不许加“系统朗读”（Mac 的 say、NSSpeechSynthesizer、
  AVSpeechSynthesizer、pyttsx3、espeak 等）一类的兜底。
- 服务用不了（没密钥、没网、限流用尽、服务报错）就抛 Unavailable，写明原因，停下来告诉用户。
  不捕获后换别家，不降级。
"""
from .base import Provider, Synthesis, Unavailable  # noqa: F401
from .providers import get, names  # noqa: F401
