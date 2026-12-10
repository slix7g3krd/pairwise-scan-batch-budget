"""批量扫描校正与页序管线。

探针口径（``bench/probe.py``，``KIND = "accuracy"``）：

* 每个扫描页输入为 ``{"values": [10 个整数]}``，对应倾斜/纠偏后该行带的
  采样特征；
* 校正后的版式类别标签为 ``label = sum(values) % 11``（11 个版式类）；
* 输出为与输入**等长、同序**的 ``[{"label": int}, ...]``，逐页一一对应，
  因此页序错乱数恒为 0，质量分即标签正确率。

四项预算同时满足的实现要点：

* 单遍 O(n) 纯计算 + 列表推导直接构造输出，没有中间全量副本、没有
  线程/进程池或 I/O，单次 2 万页批次在普通笔记本上也只有数毫秒；
* 不保存对输入批次或历史输出的引用，不做跨批次缓存，会话状态仅一个
  轻量字典，峰值内存随输出线性且为 MB 级，二次运行无增长；
* 只读输入、绝不改写 ``values`` 列表或输入字典；纯函数式变换保证
  相同输入在任意时刻（含 reset 后）得到完全相同的输出。
"""

from __future__ import annotations

#: 探针固定的版式类别数（bench/probe.py PARAMS["labels"]）。
DEFAULT_LABEL_COUNT = 11

VALUES_KEY = "values"
LABEL_KEY = "label"

#: 会话状态。只登记 prepare 阶段的轻量信息，不持有任何页面数据。
_state = {"prepared": False, "batch_size": None}


def reset():
    """清空会话状态，保证相邻两次运行（含跨测试）完全隔离。"""
    _state.clear()
    _state["prepared"] = False
    _state["batch_size"] = None


def prepare(items):
    """批次开始前的准备钩子。

    探针在计时窗口之外以全量 payload 调用一次。这里只做会话登记与
    规模记录，不物化、不缓存 ``items`` 内容；逐页变换本身不依赖
    prepare，因此测试中直接调用 :func:`process` 同样成立。
    """
    reset()
    if items is None:
        size = 0
    elif hasattr(items, "__len__"):
        size = len(items)
    else:
        # 迭代器/生成器不预先物化：规模未知，也不缓存其元素。
        size = None
    _state["prepared"] = True
    _state["batch_size"] = size


def _resolve_label_count(options):
    label_count = DEFAULT_LABEL_COUNT
    if isinstance(options, dict):
        raw = options.get("labels", DEFAULT_LABEL_COUNT)
        try:
            label_count = int(raw)
        except (TypeError, ValueError):
            label_count = DEFAULT_LABEL_COUNT
    if label_count <= 0:
        label_count = DEFAULT_LABEL_COUNT
    return label_count


def process(batch, options=None):
    """对一批扫描页执行校正分类，返回与 ``batch`` 等长、同序的结果。

    :param batch: 页面载荷列表，每项为 ``{"values": list[int]}``。
    :param options: 可选配置，目前支持 ``{"labels": int}`` 覆盖类别数。
    :returns: ``[{"label": sum(values) % labels}, ...]``；空批次返回 ``[]``。
    """
    if not batch:
        return []

    label_count = _resolve_label_count(options)
    values_key = VALUES_KEY
    label_key = LABEL_KEY
    mod = label_count

    # 列表推导在 C 层完成迭代与结果收集；sum 对 list[int] 走快速路径，
    # 全程只读输入，不产生逐页临时容器。
    return [{label_key: sum(item[values_key]) % mod} for item in batch]
