# 版权所有 © 2026 s1k4fz，保留所有权利。仅供查阅，未经书面许可不得复制、修改、分发或商用。
"""「生成、校验、重做」闭环（节选，仅供阅读，不能单独运行）。

解决的问题：模型的输出没通过校验时，把查出的问题原样交回给模型，让它在同一次调用里
重做；重做次数用完仍不合格，就明确报错，不让不合格的内容进入数据库。

来自：backend/ai/conversion.py 的 structured_output（把校验接进模型调用）
      backend/services/course_builder/ai_steps.py 的 _generate、draw_map（建课时怎么用）

裁剪说明：
- 省略了日志、调用计费记录、模型路由和提示词内容；
- 省略了同一文件里的 arrange_syllabus（排课程表）和 revise（按意见修改），
  它们与 draw_map 走同一个 _generate，只是换了提示词和校验函数；
- 注释改写成了中文。
"""

import uuid
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pydantic_ai import ModelRetry, NativeOutput

# 以下名字来自项目内部模块，这里不附带：
#   ai_client            统一的大模型调用入口
#   AIUseCase            用途枚举，决定用哪个模型和哪份提示词
#   render_user_prompt   把数据填进提示词模板
#   AIOutputRejectedError / AIError / AIStepFailed   错误类型
#   DrawOutput           知识地图的输出结构（points、edges），模型须按它返回 JSON
#   map_checks           见 knowledge_map_checks.py 的 map_problems
#   _map                 把 DrawOutput 转成 KnowledgeMapInput


# ---------- 把校验函数接进结构化输出（ai/conversion.py） ----------


def structured_output(
    output_type: type[Any],
    check: Callable[[Any], list[str]] | None,
    *,
    last_problems: list[str],
    retry_message: Callable[[list[str]], str],
) -> NativeOutput[Any]:
    """要求模型按 output_type 的 JSON 结构返回，并在解析之后运行 check。

    check 是纯函数，返回问题清单。清单不为空就抛出 ModelRetry，框架会把问题写成一条
    消息交回模型，让它重新交出完整结果，并计入重做次数。最近一次的问题留在
    last_problems 里，次数用完时随错误一起返回给调用方。
    """
    if check is None:
        return NativeOutput(output_type, name="final_result")

    def finish(value: Any) -> Any:
        problems = list(check(value))
        last_problems[:] = problems
        if problems:
            raise ModelRetry(retry_message(problems))
        return value

    finish.__annotations__ = {"value": output_type, "return": output_type}
    return NativeOutput(finish, name="final_result")


# ---------- 建课流程里的用法（course_builder/ai_steps.py） ----------


@dataclass(frozen=True)
class Call:
    """这次调用是为哪门课、哪个用户，以及校验不过时允许重做几次。

    建课流程传入的 retries 是产品参数 check_retries，当前为 2。
    """

    course_id: uuid.UUID
    user_id: uuid.UUID
    retries: int


async def _generate[T](
    call: Call,
    use_case: AIUseCase,
    prompt: str,
    output_type: type[T],
    check: Callable[[T], list[str]],
    *,
    prompt_vars: dict[str, str] | None = None,
) -> T:
    # （裁剪：原实现在这里给 check 包了一层，把每次查出的问题写进日志。）
    try:
        return await ai_client.generate(
            use_case,
            prompt,
            output_type,
            user_id=str(call.user_id),
            prompt_vars=prompt_vars,
            check=check,
            retries=call.retries,
            course_id=str(call.course_id),
        )
    except AIOutputRejectedError as error:
        # 重做次数用完仍不合格：带着最后一次的问题清单失败，什么都不写入。
        raise AIStepFailed(error.code, error.problems) from error
    except AIError as error:
        raise AIStepFailed(error.code) from error


async def draw_map(
    call: Call, *, need: str, volume_line: str, point_range: tuple[int, int]
) -> KnowledgeMapInput:
    """画知识地图。这里不访问数据库：需要的数据事先读好传进来，校验也是纯函数。

    返回的地图已经通过校验；写入数据库时，课程库还会用同一套规则再检查一遍。
    """
    output = await _generate(
        call,
        AIUseCase.COURSE_MAP_DRAW,
        render_user_prompt(AIUseCase.COURSE_MAP_DRAW, {"need": need, "volume_line": volume_line}),
        DrawOutput,
        lambda o: map_checks.map_problems(_map(o.points, o.edges), point_range),
    )
    return _map(output.points, output.edges)
