# 版权所有 © 2026 s1k4fz，保留所有权利。仅供查阅，未经书面许可不得复制、修改、分发或商用。
"""运行示例：python3 demo.py（Python 3.10 及以上，不需要安装任何依赖）

演示 core/ 里两个可以独立运行的模块：知识地图校验、动态规划排期。
示例数据是为演示手写的，不是模型的真实输出。
"""

from datetime import date, timedelta
from itertools import combinations_with_replacement

from core.knowledge_map_checks import (
    ChapterInput,
    EdgeInput,
    KnowledgeMapInput,
    LessonInput,
    SyllabusInput,
    UnitInput,
    check_syllabus_with_map,
    map_problems,
)
from core.schedule_algorithm import Slot, ideal_days, plan

WEEKDAY = "一二三四五六日"


def show(title: str, problems: list[str]) -> None:
    print(title)
    if not problems:
        print("  通过")
    for problem in problems:
        print(f"  问题：{problem}")


# ---------- 一、知识地图与课程表校验 ----------


def knowledge_map(points: list[str], edges: list[tuple[str, str]]) -> KnowledgeMapInput:
    return KnowledgeMapInput(points=points, edges=[EdgeInput(before=a, after=b) for a, b in edges])


def syllabus(*lessons: list[str]) -> SyllabusInput:
    return SyllabusInput(
        name="导数入门",
        chapters=[
            ChapterInput(
                name="导数及其应用",
                units=[
                    UnitInput(
                        name="从变化率到极值",
                        lessons=[
                            LessonInput(title="、".join(points), goal="理解并会用", points=points)
                            for points in lessons
                        ],
                    )
                ],
            )
        ],
    )


def demo_checks() -> None:
    print("一、知识地图与课程表校验\n")
    points = ["平均变化率", "导数的定义", "导数的几何意义", "求导法则", "单调性与导数", "极值与最值"]
    chain = list(zip(points, points[1:]))

    # 有问题的一版：单调性与求导法则互为前置（成环），「极限」没有和任何知识点相连。
    wrong = knowledge_map([*points, "极限"], [*chain, ("单调性与导数", "求导法则")])
    show("知识地图，有问题的一版：", map_problems(wrong, (5, 10)))

    right = knowledge_map(["极限", *points], [("极限", "导数的定义"), *chain])
    show("知识地图，改正后：", map_problems(right, (5, 10)))

    # 课程表漏了「极限」，多出地图里没有的「洛必达法则」，还把几何意义排到了定义前面。
    bad = syllabus(["平均变化率", "导数的几何意义"], ["导数的定义", "求导法则"], ["单调性与导数", "极值与最值", "洛必达法则"])
    show("课程表，有问题的一版：", check_syllabus_with_map(bad, right))

    good = syllabus(["极限", "平均变化率"], ["导数的定义", "导数的几何意义"], ["求导法则"], ["单调性与导数", "极值与最值"])
    show("课程表，改正后：", check_syllabus_with_map(good, right))


# ---------- 二、排期 ----------


def demo_schedule() -> None:
    print("\n二、动态规划排期\n")
    start = date(2027, 1, 4)  # 周一
    weights = [2, 3, 1, 2, 4, 2, 3, 1]  # 八节课，每节课的知识点个数
    study_weekdays = [0, 2, 4, 5]  # 每周一、三、五、六学习
    load = {start: 5.0, start + timedelta(days=4): 4.0, start + timedelta(days=9): 3.0}  # 其他课程已占的负荷

    end = start + timedelta(days=13)  # 两周
    result = plan(weights, start=start, end=end, study_weekdays=study_weekdays, load=load, comfort=6)
    print("两周内学完八节课：")
    for slot in result.slots:
        lessons = [i for i, day in enumerate(result.dates) if day == slot.day]
        total = slot.existing + sum(weights[i] for i in lessons)
        names = "、".join(f"第 {i + 1} 课" for i in lessons) or "不排新课"
        print(
            f"  {slot.day:%m-%d} 周{WEEKDAY[slot.day.weekday()]}  "
            f"已有 {slot.existing:g}，合计 {total:g}  {'■' * int(slot.existing)}{'□' * int(total - slot.existing)}  {names}"
        )

    # 用穷举核对：列出所有保持先后顺序的排法，确认动态规划给出的就是最优的。
    def score(placement: tuple[int, ...]) -> tuple[float, float]:
        totals = [slot.existing for slot in result.slots]
        for weight, j in zip(weights, placement):
            totals[j] += weight
        return sum(t * t for t in totals), float(sum((j - t) ** 2 for j, t in zip(placement, target)))

    target = ideal_days(weights, result.slots)
    index = {slot.day: j for j, slot in enumerate(result.slots)}
    ours = score(tuple(index[day] for day in result.dates))
    best = min(score(p) for p in combinations_with_replacement(range(len(result.slots)), len(weights)))
    assert ours == best, (ours, best)
    print(f"  每日总负荷平方和 {ours[0]:g}，与穷举所有排法得到的最优值一致")

    free = plan(weights, start=start, end=None, study_weekdays=study_weekdays, load=load, comfort=6)
    print("不设截止日期，每天的舒适负荷为 6：")
    print(f"  自动选用 {len(free.slots)} 个学习日，{free.dates[-1]:%m-%d} 学完，最忙的一天负荷为 {free.peak:g}")


if __name__ == "__main__":
    demo_checks()
    demo_schedule()
