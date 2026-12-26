"""每个检查项是 checks/ 下的一个模块，提供：
- run(prod)：对一部片跑检查，返回 Result。

结果分四种：通过、不通过、需人看（半自动，出了对照材料但结论要人或 AI 下）、未检查（缺数据，写明缺什么）。
检查做不扎实的，要在 LIMITS 里如实写明，不能假装通过。"""
from dataclasses import dataclass, field

PASS, FAIL, REVIEW, SKIP = '通过', '不通过', '需人看', '未检查'


@dataclass
class Result:
    name: str
    status: str
    summary: str
    findings: list = field(default_factory=list)
    limits: str = ''
    files: list = field(default_factory=list)

    def line(self):
        return f'[{self.status}] {self.name}：{self.summary}'
