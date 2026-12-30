# 版权所有 © 2026 s1k4fz，保留所有权利。仅供查阅，未经书面许可不得复制、修改、分发或商用。
"""知识地图与课程表的结构校验。

解决的问题：大模型生成的知识地图和课程表可能自相矛盾（依赖成环、重名、凭空多出或
漏掉知识点、先学后面的再学前面的）。这里用确定性的程序逐条查出问题，返回问题清单；
清单为空才算通过，不为空则交回模型重做（重做的部分见 generate_check_redo.py）。

来自：backend/services/course_library/checks.py（结构校验本体）
      backend/services/course_builder/map_checks.py（知识点数量、孤立知识点两条规则）

与原文件的差别：
- 数据结构原来是 Pydantic 模型，这里换成字段相同的标准库 dataclass，便于单独运行；
- 注释改写成了中文；函数体与原实现一致。
"""

from collections.abc import Sequence
from dataclasses import dataclass

Edge = tuple[str, str]  # (先学, 后学)


# ---------- 数据结构（裁剪自 course_library/types.py，只留校验用到的） ----------


@dataclass
class EdgeInput:
    """一条连线：学 after 之前要先会 before。"""

    before: str
    after: str


@dataclass
class KnowledgeMapInput:
    points: list[str]
    edges: list[EdgeInput]


@dataclass
class LessonInput:
    title: str
    goal: str
    points: list[str]


@dataclass
class UnitInput:
    name: str
    lessons: list[LessonInput]


@dataclass
class ChapterInput:
    name: str
    units: list[UnitInput]


@dataclass
class SyllabusInput:
    name: str
    chapters: list[ChapterInput]


# ---------- 环检测 ----------


def find_cycle(points: Sequence[str], edges: Sequence[Edge]) -> list[str] | None:
    """找出一个环，形如 [a, b, ..., a]；没有环返回 None。

    做法是拓扑排序：反复拿掉一个「没有任何前置」的知识点，连同它发出的连线。
    能全部拿完，说明是有向无环图；拿不完，剩下的点里必有环，从其中一个点沿连线
    往回走，直到走到重复的点，这一段就是环。

    自己连自己的边在这里忽略，由 knowledge_map_problems 单独报告。
    """
    left = list(points)
    remaining = [(a, b) for a, b in edges if a != b]
    while True:
        free = next((k for k in left if not any(b == k for _, b in remaining)), None)
        if free is None:
            break
        left = [k for k in left if k != free]
        remaining = [(a, b) for a, b in remaining if a != free]
    if not left:
        return None
    path = [left[0]]
    while True:
        current = path[-1]
        prev = next((a for a, b in remaining if b == current), None)
        if prev is None:
            return path
        if prev in path:
            at = path.index(prev)
            return [prev, *reversed(path[at + 1 :]), prev]
        path.append(prev)


# ---------- 知识地图 ----------


def knowledge_map_problems(points: Sequence[str], edges: Sequence[Edge]) -> list[str]:
    """至少有一个知识点；名称非空且不重复；每条连线的两头都是地图里的知识点、
    不是同一个点、不重复；没有环（有连线悬空时不找环，先把悬空的改对）。"""
    problems: list[str] = []
    if not points:
        problems.append("知识地图里没有知识点")
    for i, name in enumerate(points):
        if not name:
            problems.append("有一个知识点没有名称")
        elif points.index(name) != i:
            problems.append(f"名称重复：「{name}」")
    broken = False
    for i, (a, b) in enumerate(edges):
        if a not in points or b not in points:
            problems.append(f"连线的一头不是这份地图里的知识点：{a} → {b}")
            broken = True
        elif a == b:
            problems.append(f"「{a}」连到了自己")
        elif list(edges).index((a, b)) != i:
            problems.append(f"连线重复：{a} → {b}")
    loop = None if broken else find_cycle(points, edges)
    if loop:
        problems.append(f"连线绕圈了：{' → '.join(loop)}")
    return problems


def point_count_problems(points: list[str], point_range: tuple[int, int]) -> list[str]:
    """知识点总数要落在所选课程体量的范围里（范围由调用方传入）。"""
    low, high = point_range
    if low <= len(points) <= high:
        return []
    return [f"知识点有 {len(points)} 个，不在 {low} 到 {high} 个之间"]


def isolated_point_problems(knowledge_map: KnowledgeMapInput) -> list[str]:
    """没有任何连线的知识点。空名和重名已由上面报告，这里不再重复。"""
    names = [name.strip() for name in knowledge_map.points]
    touched = {
        name.strip() for edge in knowledge_map.edges for name in (edge.before, edge.after)
    }
    problems: list[str] = []
    for i, name in enumerate(names):
        if name and names.index(name) == i and name not in touched:
            problems.append(f"「{name}」没有任何连线")
    return problems


# ---------- 课程表 ----------


def syllabus_problems(
    syllabus: SyllabusInput, points: Sequence[str], edges: Sequence[Edge]
) -> list[str]:
    """对照知识地图检查课程表。

    课程、章、单元、课都不能缺名称或为空；从上往下读，课程表里的每个知识点都属于
    这份地图，地图里的每个知识点恰好出现一次；对每条连线，先学的要排在后学的前面。
    """
    problems: list[str] = []
    order: list[str] = []
    if not syllabus.name:
        problems.append("课程没有名称")
    if not syllabus.chapters:
        problems.append("没有章节")
    for chapter in syllabus.chapters:
        if not chapter.name:
            problems.append("有一个章节没有名称")
        if not chapter.units:
            problems.append(f"章节「{chapter.name}」是空的")
        for unit in chapter.units:
            if not unit.name:
                problems.append("有一个单元没有名称")
            if not unit.lessons:
                problems.append(f"单元「{unit.name}」是空的")
            for lesson in unit.lessons:
                if not lesson.title or not lesson.goal:
                    problems.append("有一节课缺标题或目标")
                if not lesson.points:
                    problems.append(f"课「{lesson.title}」是空的")
                for point in lesson.points:
                    if point not in points:
                        problems.append(f"「{point}」不是这门课的知识点")
                    order.append(point)
    for name in points:
        count = order.count(name)
        if count == 0:
            problems.append(f"「{name}」没有位置")
        if count > 1:
            problems.append(f"「{name}」有 {count} 个位置")
    for a, b in edges:
        ia = order.index(a) if a in order else -1
        ib = order.index(b) if b in order else -1
        if ia >= 0 and ib >= 0 and ia > ib:
            problems.append(f"「{a}」应该排在「{b}」前面")
    return problems


# ---------- 对外入口：先去掉名称首尾空白，再检查 ----------


def canonical_point_name(name: str) -> str:
    """知识点名称的统一写法：去掉首尾空白，其余不动。"""
    return name.strip()


def canonical_map(knowledge_map: KnowledgeMapInput) -> tuple[list[str], list[Edge]]:
    return (
        [canonical_point_name(name) for name in knowledge_map.points],
        [
            (canonical_point_name(edge.before), canonical_point_name(edge.after))
            for edge in knowledge_map.edges
        ],
    )


def canonical_syllabus(syllabus: SyllabusInput) -> SyllabusInput:
    return SyllabusInput(
        name=syllabus.name.strip(),
        chapters=[
            ChapterInput(
                name=chapter.name.strip(),
                units=[
                    UnitInput(
                        name=unit.name.strip(),
                        lessons=[
                            LessonInput(
                                title=lesson.title.strip(),
                                goal=lesson.goal.strip(),
                                points=[canonical_point_name(p) for p in lesson.points],
                            )
                            for lesson in unit.lessons
                        ],
                    )
                    for unit in chapter.units
                ],
            )
            for chapter in syllabus.chapters
        ],
    )


def check_knowledge_map(knowledge_map: KnowledgeMapInput) -> list[str]:
    points, edges = canonical_map(knowledge_map)
    return knowledge_map_problems(points, edges)


def map_problems(knowledge_map: KnowledgeMapInput, point_range: tuple[int, int]) -> list[str]:
    """建课时对知识地图的完整检查：结构、数量、孤立知识点。"""
    return [
        *check_knowledge_map(knowledge_map),
        *point_count_problems(knowledge_map.points, point_range),
        *isolated_point_problems(knowledge_map),
    ]


def check_syllabus_with_map(
    syllabus: SyllabusInput, knowledge_map: KnowledgeMapInput
) -> list[str]:
    """对照调用方手里的知识地图检查课程表，不访问数据库。

    裁剪说明：原项目在 course_builder/syllabus_checks.py 里还有一条「每个单元不超过
    若干节课」的规则，这里省略。
    """
    points, edges = canonical_map(knowledge_map)
    return syllabus_problems(canonical_syllabus(syllabus), points, edges)
