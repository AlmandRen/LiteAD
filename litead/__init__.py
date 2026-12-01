"""LiteAD：面向服务器时序监控的轻量化异常检测与告警降噪工具包。

按功能分层：data 负责读取与预处理，models 提供 LSTM-AE 与蒸馏探针，
detection 完成评分与阈值校准，alerts 实现三级告警降噪，eval 计算各项指标。"""

__version__ = "1.0.0"

__all__ = ["__version__"]
