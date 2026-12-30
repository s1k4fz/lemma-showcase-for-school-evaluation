# 版权所有 © 2026 s1k4fz，保留所有权利。仅供查阅，未经书面许可不得复制、修改、分发或商用。
"""长时 AI 任务的租约与幂等（节选，仅供阅读，不能单独运行）。

解决的问题：一次建课要在后台连续调用几次大模型，每次可能要几分钟。期间进程可能崩溃，
队列可能把同一个任务投递两次，用户也可能点「再试一次」。这里保证：任务中断后能被发现
并从断点继续；同一步的结果不会写两遍；过期的任务不会覆盖新任务的结果。

来自：backend/services/course_builder/runner.py（执行器）
      backend/services/course_builder/steps.py（当前步骤与页面状态）
      backend/services/course_builder/store.py（建课记录的读写）

裁剪说明：
- runner.py 在一次运行结束时还有「对话收尾」（在对话里告诉用户结果并请他确认），
  与本主题无关，全部省略。保留下来的是没有关联对话时走的那条路径；
- 三个 AI 步骤（画地图、排课程表、按意见修改）各自的实现省略，只留登记表的形式；
- store.py 只保留与租约、run_id 有关的语句；BuildRow 只列出这里用到的字段；read 省略了
  按用户过滤的参数（接口层用它保证用户只能读到自己的课程）；
- 注释改写成了中文。
"""

import asyncio
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime, timedelta

from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

# 以下名字来自项目内部模块，这里不附带：
#   AsyncSessionLocal    数据库会话工厂
#   transaction          事务作用域：正常退出时提交，出现异常时回滚
#   limit_lock_wait      给行锁等待设上限，等太久就报「忙」，不无限占用连接
#   course_library       课程库：课程、知识地图、课程表的读写，写入时再次校验
#   CourseBuild          建课记录表 course_builds 的 ORM 模型，每门课一行
#   BusinessError / AIStepFailed   业务拒绝 / AI 步骤失败
#   RunState / Facts / BuildStep / BuildStatus     状态的类型定义
#   pending_revision     取出还没处理的修改意见

# 一次 AI 调用（含校验不过的重做）最长允许的时间，以及租约时长。租约比调用上限更长，
# 所以正常执行的任务不会在调用途中过期；任务死掉后，最多过 LEASE_S 秒就能被发现。
AI_CALL_LIMIT_S = 600.0
LEASE_S = 660.0


# ==================== 一、当前步骤由事实推导，不单独存储 ====================
# （steps.py）


@dataclass(frozen=True)
class Step:
    name: BuildStep
    kind: str  # "ai"：后台自动执行；"user"：等用户操作
    done: Callable[[Facts], bool]


# 「做到哪一步」不是一个存下来的进度值，而是看数据库里已经有了什么：有地图了，画地图
# 就算完成。因此写入结果和推进进度是同一件事，不会出现「结果写了、进度没改」的不一致。
STEPS: tuple[Step, ...] = (
    Step("draw_map", "ai", lambda f: f.has_map),
    Step("arrange_syllabus", "ai", lambda f: f.has_syllabus),
    Step("revise", "ai", lambda f: not f.pending_revision),
    Step("review", "user", lambda f: f.confirmed),
)
_KINDS = {step.name: step.kind for step in STEPS}


def facts_of(course: CourseInfo, revisions: list[RevisionRecord]) -> Facts:
    return Facts(
        has_map=course.counts.points > 0,
        has_syllabus=course.counts.chapters > 0,
        confirmed=course.confirmed_at is not None,
        pending_revision=pending_revision(list(revisions)) is not None,
    )


def current_step(facts: Facts) -> BuildStep:
    for step in STEPS:
        if not step.done(facts):
            return step.name
    return "done"


def is_ai_step(step: BuildStep) -> bool:
    return _KINDS.get(step) == "ai"


def _within_lease(run: RunState, now: datetime) -> bool:
    return run.lease_until is not None and run.lease_until > now


def page_status(
    step: BuildStep, run: RunState, *, now: datetime
) -> tuple[BuildStatus, str | None]:
    """页面看到的状态。记录写着「运行中」但租约已过期，说明任务中途死了，
    显示为失败（stalled），用户可以再试一次。"""
    if step == "done":
        return "done", None
    if not is_ai_step(step):
        if run.status == "running" and _within_lease(run, now):
            return "running", None
        return "waiting_user", None
    if run.status == "running":
        if _within_lease(run, now):
            return "running", None
        return "failed", "stalled"
    if run.status == "failed":
        return "failed", run.error_code
    return "failed", "not_started"


# ==================== 二、建课记录：行锁、run_id、租约 ====================
# （store.py；都在调用方的事务里执行）

_B = CourseBuild


@dataclass(frozen=True)
class BuildRow:
    course_id: uuid.UUID
    user_id: uuid.UUID
    run: RunState  # status、run_id、lease_until、error_code
    revisions: list[RevisionRecord]
    now: datetime  # 读取那一刻数据库的时间


async def read(db: AsyncSession, *, course_id: uuid.UUID, lock: bool = False) -> BuildRow | None:
    """读一条建课记录；lock=True 时用 SELECT ... FOR UPDATE 锁住这一行。

    当前时间取数据库的 now()，不取各台机器自己的时钟，判断租约时大家用同一把尺子。
    """
    stmt = select(
        _B.course_id, _B.user_id, _B.run_status, _B.run_id, _B.lease_until,
        _B.error_code, _B.revisions_json, func.now().label("now"),
    ).where(_B.course_id == course_id)
    if lock:
        await limit_lock_wait(db)
        stmt = stmt.with_for_update(of=_B)
    row = (await db.execute(stmt)).one_or_none()
    if row is None:
        return None
    return BuildRow(
        course_id=row.course_id,
        user_id=row.user_id,
        run=RunState(
            status=row.run_status,
            run_id=row.run_id,
            lease_until=row.lease_until,
            error_code=row.error_code,
        ),
        revisions=[RevisionRecord.model_validate(record) for record in row.revisions_json or []],
        now=row.now,
    )


def _lease(seconds: float) -> object:
    return func.now() + timedelta(seconds=seconds)


async def start_run(
    db: AsyncSession, *, course_id: uuid.UUID, run_id: uuid.UUID, lease_s: float
) -> None:
    """开始一次新的运行（例如用户点了「再试一次」）：换上新的 run_id，清除失败信息。
    旧任务手里的 run_id 从此对不上，它再也写不进去。"""
    await db.execute(
        update(_B)
        .where(_B.course_id == course_id)
        .values(
            run_status="running",
            run_id=run_id,
            lease_until=_lease(lease_s),
            error_code=None,
            error_problems_json=None,
        )
    )


async def renew_lease(db: AsyncSession, *, course_id: uuid.UUID, lease_s: float) -> None:
    await db.execute(update(_B).where(_B.course_id == course_id).values(lease_until=_lease(lease_s)))


async def finish_run(db: AsyncSession, *, course_id: uuid.UUID) -> None:
    """没有任务在运行了：等用户操作，或已全部完成。"""
    await db.execute(
        update(_B)
        .where(_B.course_id == course_id)
        .values(run_status="idle", run_id=None, lease_until=None, error_code=None, error_problems_json=None)
    )


async def fail_run(
    db: AsyncSession, *, course_id: uuid.UUID, code: str, problems: list[str]
) -> None:
    """在当前步骤失败。run_id 保留，这样重复投递的同一个任务会发现运行已结束并退出。"""
    await db.execute(
        update(_B)
        .where(_B.course_id == course_id)
        .values(run_status="failed", lease_until=None, error_code=code, error_problems_json=problems or None)
    )


# ==================== 三、执行器：每个 AI 步骤分三段 ====================
# （runner.py）
#
#   1. 短事务：锁住记录，确认这次运行仍归自己，推导当前步骤，续租约，读出所需数据；
#   2. 调用 AI：此时不持有任何数据库连接，等几分钟也不影响其他请求；
#   3. 新事务：再次锁住记录，再次确认归属和步骤都没变，才写入结果。

Write = Callable[[AsyncSession, BuildRow], Awaitable[None]]


@dataclass(frozen=True)
class _Refused:
    """这一步没有产出可写的内容，或写入被拒绝。"""

    code: str
    problems: list[str]


def _ours(row: BuildRow | None, run_id: uuid.UUID) -> bool:
    """这次运行是否仍归自己：记录在运行中，且 run_id 是自己手里的那个。"""
    return row is not None and row.run.status == "running" and row.run.run_id == run_id


async def _ai[T](call: Awaitable[T]) -> T:
    try:
        async with asyncio.timeout(AI_CALL_LIMIT_S):
            return await call
    except TimeoutError as error:
        raise AIStepFailed("ai_timeout") from error


# 步骤名 -> 实现。每个实现先（通过 _ai）调用模型，再返回一个「怎么写入」的函数，
# 由第三段在事务里执行。（裁剪：三个实现省略。）
_STEPS: dict[str, Callable[[_Context], Awaitable[Write]]] = {
    "draw_map": _draw_map,
    "arrange_syllabus": _arrange_syllabus,
    "revise": _revise,
}


async def _prepare(course_id: uuid.UUID, run_id: uuid.UUID) -> tuple[BuildStep, _Context] | str:
    """第一段。返回要执行的步骤和它的输入；不需要再执行时，返回这次运行如何结束。"""
    async with AsyncSessionLocal() as db, transaction(db):
        row = await read(db, course_id=course_id, lock=True)
        if row is None or not _ours(row, run_id):
            return "fenced"  # 已有新的运行，或这次运行早已结束：什么都不做
        course = await course_library.get_course(db, user_id=row.user_id, course_id=course_id)
        if course is None or course.deleted_at is not None:
            await finish_run(db, course_id=course_id)
            return "deleted"
        step = current_step(facts_of(course, row.revisions))
        if not is_ai_step(step):
            await finish_run(db, course_id=course_id)
            return step
        await renew_lease(db, course_id=course_id, lease_s=LEASE_S)
        ctx = ...  # （裁剪：读出这一步需要的知识地图、课程表和修改意见，装进 _Context）
    return step, ctx


async def _write(course_id: uuid.UUID, run_id: uuid.UUID, step: BuildStep, write: Write) -> str | _Refused | None:
    """第三段。写入成功返回 None；被拒绝返回 _Refused；否则返回这次运行如何结束。"""
    try:
        async with AsyncSessionLocal() as db, transaction(db):
            row = await read(db, course_id=course_id, lock=True)
            if row is None or not _ours(row, run_id):
                return "fenced"
            course = await course_library.get_course(db, user_id=row.user_id, course_id=course_id)
            if course is None or current_step(facts_of(course, row.revisions)) != step:
                # 同一个任务被投递了两次，另一份已经先写完这一步。
                return "stale"
            await write(db, row)
    except BusinessError as error:
        return _Refused(error.code, list(getattr(error, "problems", [])))
    return None


async def _fail(course_id: uuid.UUID, run_id: uuid.UUID, refused: _Refused) -> str:
    """把这次运行记为在当前步骤失败；已不归自己时不写。
    （裁剪：原实现先生成对话收尾，再在同一个事务里写入收尾并结束运行。）"""
    async with AsyncSessionLocal() as db, transaction(db):
        row = await read(db, course_id=course_id, lock=True)
        if row is None or not _ours(row, run_id):
            return "fenced"
        await fail_run(db, course_id=course_id, code=refused.code, problems=refused.problems)
    return "failed"


async def run(course_id: uuid.UUID, run_id: uuid.UUID) -> str:
    """后台任务主体：从当前步骤开始一步步执行，直到需要用户操作、全部完成或失败。

    重复执行是安全的：已完成的步骤会因为「事实已存在」被跳过，不归自己的运行不写任何
    内容。数据库等基础设施错误不在这里捕获，由任务队列有限次重试，仍不行再记为失败。
    """
    while True:
        prepared = await _prepare(course_id, run_id)
        if isinstance(prepared, str):
            return prepared
        step, ctx = prepared
        try:
            write_step = await _STEPS[step](ctx)
        except AIStepFailed as failure:
            return await _fail(course_id, run_id, _Refused(failure.code, failure.problems))
        ended = await _write(course_id, run_id, step, write_step)
        if isinstance(ended, _Refused):
            return await _fail(course_id, run_id, ended)
        if ended is not None:
            return ended
