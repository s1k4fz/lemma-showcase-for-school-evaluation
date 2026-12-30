# 版权所有 © 2026 s1k4fz，保留所有权利。仅供查阅，未经书面许可不得复制、修改、分发或商用。
"""智能排期：水位法求理想日，动态规划求每日负荷最均衡的排法。

解决的问题：把一门课的若干节课按顺序排到学习者选定的学习日里，避开他已经很忙的日子，
让每天的总负荷尽量接近；没有截止日期时，自动决定要用多少个学习日。

来自：backend/services/course_scheduling/algorithm.py（算法本体）
      backend/services/course_scheduling/periods.py（由星期几推出学习日）

与原文件的差别：两个文件合并成一个，注释改写成了中文；函数体与原实现一致。
只用到标准库，不访问数据库、不读时钟、不调用 AI，相同输入必得相同结果。
"""

import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, timedelta
from itertools import islice
from typing import NamedTuple

# 相差小于它的两个数视为相等。
EPS = 1e-9


class Slot(NamedTuple):
    """一个可用的学习日，以及这天已有的负荷。"""

    day: date
    existing: float


# ---------- 学习日（来自 periods.py） ----------


def study_days_from(start: date, study_weekdays: Sequence[int]) -> Iterator[date]:
    """从 start 起的所有学习日，依次给出，没有尽头。0 = 周一，6 = 周日。"""
    weekdays = set(study_weekdays)
    if not weekdays:
        raise ValueError("at least one study weekday is required")
    day = start
    while True:
        if day.weekday() in weekdays:
            yield day
        day += timedelta(days=1)


def study_days(start: date, end: date, study_weekdays: Sequence[int]) -> list[date]:
    """start 到 end（含两端）之间的学习日。"""
    weekdays = set(study_weekdays)
    return [
        start + timedelta(days=offset)
        for offset in range((end - start).days + 1)
        if (start + timedelta(days=offset)).weekday() in weekdays
    ]


# ---------- 第一步：水位法，算出每节课的理想日 ----------


def _sum(values: Sequence[float]) -> float:
    total = 0.0
    for value in values:
        total += value
    return total


def water_level(existing: Sequence[float], total: float) -> float:
    """水位：把总量为 total 的水倒进高低不平的各天，先填最空的，最后齐平的高度。"""
    ordered = sorted(existing)
    acc = 0.0
    for k in range(1, len(ordered) + 1):
        acc += ordered[k - 1]
        level = (total + acc) / k
        if k == len(ordered) or level <= ordered[k]:
            return level
    return 0.0


def ideal_amounts(weights: Sequence[float], slots: Sequence[Slot]) -> list[float]:
    """每天的理想新增量：max(0, 水位 - 已有负荷)。"""
    level = water_level([slot.existing for slot in slots], _sum(weights))
    return [max(0.0, level - slot.existing) for slot in slots]


def ideal_days(weights: Sequence[float], slots: Sequence[Slot]) -> list[int]:
    """每节课的理想日：累计理想量第一次超过「它前面所有课的份量之和」的那一天；
    都不超过就取最后一天。"""
    cumulative: list[float] = []
    running = 0.0
    for amount in ideal_amounts(weights, slots):
        running += amount
        cumulative.append(running)
    before = 0.0
    out: list[int] = []
    for weight in weights:
        j = next((i for i, value in enumerate(cumulative) if value > before + EPS), -1)
        if j < 0:
            j = len(slots) - 1
        before += weight
        out.append(j)
    return out


# ---------- 第二步：动态规划，把整节的课落到具体某天 ----------


def place(weights: Sequence[float], slots: Sequence[Slot]) -> list[int]:
    """返回每节课落在第几个学习日，课的先后不变。

    状态 (j, i)：前 j 天放下前 i 节课。转移：第 j 天放第 k+1 到第 i 节（可以不放）。
    目标按字典序比较：
      1. flat：各天总负荷的平方和最小，即每天尽量均衡；
      2. near：各课与理想日距离的平方和最小，即均衡程度相同时尽量贴近理想日。
    都相等时保留先尝试到的排法，结果因此是确定的。
    """
    n, m = len(weights), len(slots)
    prefix = [0.0]
    for weight in weights:
        prefix.append(prefix[-1] + weight)
    target = ideal_days(weights, slots)
    flat = [[math.inf] * (n + 1) for _ in range(m + 1)]
    near = [[math.inf] * (n + 1) for _ in range(m + 1)]
    came = [[0] * (n + 1) for _ in range(m + 1)]
    flat[0][0] = 0.0
    near[0][0] = 0.0
    for j in range(1, m + 1):
        existing = slots[j - 1].existing
        for i in range(n + 1):
            far = 0.0
            for k in range(i, -1, -1):
                if k < i:
                    far += (j - 1 - target[k]) ** 2
                if flat[j - 1][k] == math.inf:
                    continue
                load = existing + prefix[i] - prefix[k]
                a = flat[j - 1][k] + load * load
                b = near[j - 1][k] + far
                if a < flat[j][i] - EPS or (abs(a - flat[j][i]) < EPS and b < near[j][i] - EPS):
                    flat[j][i] = a
                    near[j][i] = b
                    came[j][i] = k
    # 沿 came 往回走，还原每天放了哪几节课。
    out = [0] * n
    i = n
    for j in range(m, 0, -1):
        k = came[j][i]
        for x in range(k, i):
            out[x] = j - 1
        i = k
    return out


def peak_of(weights: Sequence[float], slots: Sequence[Slot], placement: Sequence[int]) -> float:
    """最忙的一天：在排了新课的那些天里，总负荷的最大值。"""
    added: dict[int, float] = {}
    for i, j in enumerate(placement):
        added[j] = added.get(j, 0.0) + weights[i]
    return max(slots[j].existing + value for j, value in sorted(added.items()))


# ---------- 对外入口 ----------


@dataclass
class Plan:
    """排期结果：每节课一个日期、最忙一天的负荷、用到的学习日；
    没有截止日期时，还记录试过的天数和各自的峰值。"""

    dates: list[date]
    peak: float
    slots: list[Slot]
    tried: list[tuple[int, float]] = field(default_factory=list)


def plan(
    weights: Sequence[float],
    *,
    start: date,
    end: date | None,
    study_weekdays: Sequence[int],
    load: Mapping[date, float],
    comfort: float,
) -> Plan:
    """排期。

    weights 是每节课的份量（知识点个数；重排时可以是没学完的那部分，允许小数），
    load 是各天已有的负荷，comfort 是每天感觉舒适的负荷。

    有截止日期：排进 start 到 end 之间的学习日。
    没有截止日期（或已经过了）：先找出能在舒适负荷以内装下全部份量的最少天数 m，
    再从 m 天开始逐个增加天数尝试，取峰值最低的排法，峰值一旦不超过 comfort 就停。

    结果总是满足：每节课恰好一个日期；前面的课不晚于后面的课；日期都是学习日且不早于
    start；用到截止日期时不晚于 end。
    """
    if comfort <= 0:
        raise ValueError("comfort load must be positive")
    if not weights:
        return Plan(dates=[], peak=0.0, slots=[])
    fixed = (
        [Slot(day, load.get(day, 0.0)) for day in study_days(start, end, study_weekdays)]
        if end is not None
        else []
    )
    if fixed:
        placement = place(weights, fixed)
        return Plan(
            dates=[fixed[j].day for j in placement],
            peak=peak_of(weights, fixed, placement),
            slots=fixed,
        )

    # 没有截止日期，或截止日期已经过去。
    days = study_days_from(start, study_weekdays)
    available: list[Slot] = []

    def first(count: int) -> list[Slot]:
        while len(available) < count:
            day = next(days)
            available.append(Slot(day, load.get(day, 0.0)))
        return available[:count]

    total = _sum(weights)
    m0 = 0
    room = 0.0
    while room < total - EPS:
        room += max(0.0, comfort - first(m0 + 1)[m0].existing)
        m0 += 1
    best: tuple[list[int], float, int] | None = None
    tried: list[tuple[int, float]] = []
    for m in range(max(m0, 1), max(m0, 1) + len(weights) + 1):
        slots = first(m)
        placement = place(weights, slots)
        peak = peak_of(weights, slots, placement)
        tried.append((m, peak))
        if best is None or peak < best[1] - EPS:
            best = (placement, peak, m)
        if peak <= comfort + EPS:
            break
    assert best is not None
    placement, peak, m = best
    slots = list(islice(available, m))
    return Plan(dates=[slots[j].day for j in placement], peak=peak, slots=slots, tried=tried)
