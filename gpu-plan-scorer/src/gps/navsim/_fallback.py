"""回退路径统一留痕：默认静默（parity 已锚定两条路径等价），
设 GPS_FALLBACK_DEBUG=1（或旧的 GPS_NC_DEBUG=1）时向 stderr 打印
回退事件与原因——回退不应无声。"""
import os
import sys


def fallback_log(tag: str, exc: BaseException) -> None:
    if os.environ.get('GPS_FALLBACK_STRICT'):
        # 测试模式：回退即失败（parity 测试无法区分哪条路径在跑——
        # 2026-09-24 pytest 吞 stderr 致 triton 解包笔误静默回退 2 轮）
        raise RuntimeError(f'[gps] {tag} fallback in GPS_FALLBACK_STRICT mode') from exc
    if os.environ.get('GPS_FALLBACK_DEBUG') or os.environ.get('GPS_NC_DEBUG'):
        print(f'[gps] {tag} fallback: {exc!r}', file=sys.stderr)
