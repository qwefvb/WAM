"""全局测试配置：回退即失败——parity 测试必须锚定生产路径。

（2026-09-24 教训：pytest 捕获 stderr，GPS_FALLBACK_DEBUG 的回退
日志不可见——triton 解包笔误静默回退 torch 链两轮未被测试察觉。）"""
import os

os.environ["GPS_FALLBACK_STRICT"] = "1"
