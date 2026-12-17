import re

import gradio as gr

from pathlib import Path

from agent.api_client import APIClient
from agent.memory import ConversationMemory
from agent.knowledge_base import PrivateKnowledgeBase
from agent.vector_db import VectorDatabase
from agent.prompts import build_system_prompt

from agent.input_parser import (
    parse_user_input,
    build_parser_context,
    format_parse_preview
)

from agent.task_router import (
    get_task_strategy,
    get_strategy_name
)

from agent.image_handler import (
    process_image,
    format_image_info
)

from agent.url_loader import (
    load_url,
    build_url_context,
    format_url_status,
    extract_first_url
)


# ==========================================
# 1. 初始化模块
# ==========================================

client = APIClient()
memory = ConversationMemory()
knowledge_base = PrivateKnowledgeBase()

# 本地私有向量数据库（懒加载：第一次检索时才建库 / 读盘）
vector_db = None
vector_db_failed = False


def get_vector_db():
    """获取向量数据库；首次调用时若库为空会自动从知识库建库。

    任何失败都只返回 None，绝不影响主程序启动和原有 TF-IDF 检索。
    """

    global vector_db
    global vector_db_failed

    if vector_db_failed:

        return None

    if vector_db is None:

        try:

            vector_db = VectorDatabase()

            if vector_db.count() == 0:

                vector_db.build_from_knowledge()

        except Exception as error:

            print(
                "向量数据库初始化失败（已回退 TF-IDF 知识库）：",
                error
            )

            vector_db = None
            vector_db_failed = True

            return None

    return vector_db


def build_vector_db_status():
    """给网页记忆状态栏用的一行向量库说明。"""

    try:

        db = get_vector_db()

        if db is None:

            return "- 向量数据库：未启用（回退 TF-IDF 知识库）"

        return (
            f"- 向量数据库：已加载 {db.count()} 条向量"
            f"（{db.embedder.name}，{db.dim} 维）"
        )

    except Exception as error:

        print("读取向量数据库状态失败：", error)

        return "- 向量数据库：状态读取失败"


# ==========================================
# 2. 记忆状态
# ==========================================

def build_memory_status():

    total_exchanges = memory.get_exchange_count()

    summarized_messages = (
        memory.get_summarized_message_count()
    )

    summarized_exchanges = (
        summarized_messages // 2
    )

    summary = memory.get_summary()

    recent_exchanges = min(
        total_exchanges,
        10
    )

    summary_status = (
        "已建立"
        if summary
        else "尚未建立"
    )

    return (
        "### 记忆状态\n"
        f"- 已保存对话：{total_exchanges} 轮\n"
        f"- 近期上下文：{recent_exchanges} 轮\n"
        f"- 长期摘要：{summary_status}\n"
        f"- 已摘要历史：{summarized_exchanges} 轮\n"
        + build_vector_db_status()
    )


# ==========================================
# 3. 回答策略预览
# ==========================================

def build_strategy_preview(parsed):

    task_type = parsed.get(
        "task_type",
        "一般问答"
    )

    strategy_name = get_strategy_name(
        task_type
    )

    return (
        f"当前回答策略：{strategy_name}"
    )


# ==========================================
# 4. 实时更新输入信息
# ==========================================

def update_input_info(user_message):

    user_message = user_message or ""

    count = len(user_message)

    char_result = (
        f"当前字符数：{count}/500"
    )

    if not user_message.strip():

        return (
            char_result,
            "等待输入...",
            "当前回答策略：等待识别..."
        )

    try:

        parsed = parse_user_input(
            user_message
        )

        preview_result = (
            format_parse_preview(
                parsed
            )
        )

        strategy_result = (
            build_strategy_preview(
                parsed
            )
        )

    except Exception as error:

        print(
            "实时需求解析失败：",
            error
        )

        preview_result = (
            "需求识别暂时失败，"
            "发送后仍会再次尝试解析。"
        )

        strategy_result = (
            "当前回答策略：等待识别..."
        )

    return (
        char_result,
        preview_result,
        strategy_result
    )


# ==========================================
# 5. 图片文件列表处理
# ==========================================

def normalize_image_files(image_files):

    if image_files is None:

        return []

    if isinstance(
        image_files,
        (str, Path)
    ):

        image_files = [
            image_files
        ]

    result = []

    for item in image_files:

        if isinstance(
            item,
            (str, Path)
        ):

            result.append(
                str(item)
            )

        elif hasattr(
            item,
            "path"
        ):

            result.append(
                str(item.path)
            )

        elif hasattr(
            item,
            "name"
        ):

            result.append(
                str(item.name)
            )

    return result


# ==========================================
# 6. 图片预览更新
# ==========================================

def update_image_preview(image_files):

    files = normalize_image_files(
        image_files
    )

    if not files:

        return (
            [],
            "尚未选择图片。"
        )

    if len(files) > 5:

        return (
            files[:5],
            "已选择超过5张图片。"
            "单次最多处理5张，"
            "请删除多余图片后再发送。"
        )

    return (
        files,
        f"已选择 {len(files)} 张图片，"
        "点击发送后将进行格式验证，"
        "并作为视觉输入发送给模型。"
    )


# ==========================================
# 7. 图片处理
# ==========================================

def process_uploaded_images(image_files):

    files = normalize_image_files(
        image_files
    )

    if not files:

        return (
            [],
            "本轮没有上传图片。",
            ""
        )

    if len(files) > 5:

        raise ValueError(
            "单次最多上传5张图片。"
        )

    results = []
    context_parts = []
    status_parts = []

    for index, file_path in enumerate(
        files,
        start=1
    ):

        result = process_image(
            file_path
        )

        if not result.get(
            "success"
        ):

            raise ValueError(
                f"第 {index} 张图片处理失败："
                f"{result.get('message')}"
            )

        results.append(
            result
        )

        status_parts.append(
            format_image_info(
                result
            )
        )

        context_parts.append(
            f"第 {index} 张图片：\n"
            f"- 图片编号：{result['image_id']}\n"
            f"- 文件名称：{result['file_name']}\n"
            f"- 图片格式：{result['format']}\n"
            f"- 图片尺寸："
            f"{result['width']} × "
            f"{result['height']} px"
        )

    image_context = (
        "\n\n".join(
            context_parts
        )
    )

    image_status = (
        f"图片处理成功，"
        f"共保存并发送 {len(results)} 张图片。\n\n"
        + "\n\n".join(
            status_parts
        )
    )

    return (
        results,
        image_status,
        image_context
    )


# ==========================================
# 8. 记忆内容清洗
# ==========================================

def sanitize_memory_content(content):

    if content is None:

        return ""

    content = str(
        content
    )

    content = re.sub(
        r"data:image/"
        r"[a-zA-Z0-9.+-]+;"
        r"base64,"
        r"[A-Za-z0-9+/=\s]+",
        "[图片数据已省略]",
        content,
        flags=re.IGNORECASE
    )

    image_extensions = (
        r"(?:png|jpg|jpeg|webp|gif|bmp|tiff|tif)"
    )

    content = re.sub(
        rf"(?<!\S)/"
        rf"[^\s\n]+?"
        rf"\.{image_extensions}",
        "[本地图片路径已省略]",
        content,
        flags=re.IGNORECASE
    )

    content = re.sub(
        rf"(?<!\S)"
        rf"[A-Za-z]:\\"
        rf"[^\n]+?"
        rf"\.{image_extensions}",
        "[本地图片路径已省略]",
        content,
        flags=re.IGNORECASE
    )

    return content.strip()


# ==========================================
# 9. 构造写入记忆的用户消息
# ==========================================

def build_memory_user_message(
    user_message,
    image_count=0
):

    text = (
        user_message.strip()
        if user_message
        and user_message.strip()
        else ""
    )

    text = sanitize_memory_content(
        text
    )

    if image_count > 0:

        image_memory_note = (
            f"[本轮曾上传 {image_count} 张图片。"
            "图片像素未保存在文本对话历史中；"
            "后续轮次不能直接重新查看这些旧图片。"
            "可以继续使用本轮已经形成的文字结论。"
            "如果后续问题必须依赖图片中的具体视觉细节，"
            "需要用户重新上传对应图片。]"
        )

        if text:

            return (
                f"{text}\n\n"
                f"{image_memory_note}"
            )

        return image_memory_note

    return text


# ==========================================
# 10. 历史消息格式化
# ==========================================

def format_messages_for_summary(messages):

    blocks = []

    for message in messages:

        role = message.get(
            "role",
            ""
        )

        content = message.get(
            "content",
            ""
        )

        content = (
            sanitize_memory_content(
                content
            )
        )

        if not content:

            continue

        if role == "user":

            speaker = "用户"

        elif role == "assistant":

            speaker = "AI"

        else:

            continue

        blocks.append(
            f"{speaker}：{content}"
        )

    return "\n\n".join(
        blocks
    )


# ==========================================
# 11. 长期记忆摘要
# ==========================================

def update_long_term_summary():

    if not memory.needs_summary(
        recent_exchanges=10,
        batch_exchanges=5
    ):

        return

    old_messages = (
        memory.get_messages_for_summary(
            recent_exchanges=10
        )
    )

    if not old_messages:

        return

    old_summary = (
        memory.get_summary()
    )

    conversation_text = (
        format_messages_for_summary(
            old_messages
        )
    )

    if not conversation_text:

        return

    summary_system_prompt = """
你是 Personal AI Agent 的长期记忆整理模块。

你的任务是将较早历史对话压缩成简洁、准确、
未来仍有使用价值的长期记忆。

规则：

1. 只保留未来可能继续使用的信息。
2. 优先保留用户长期偏好、持续项目、重要决定、
   持续目标、规则约束和后续可能再次引用的重要背景。
3. 删除普通寒暄、临时低价值内容、重复信息、
   AI自己的冗长解释、失效信息、本地路径、
   临时文件名、Base64数据以及无价值图片元数据。
4. 不得编造。
5. 不得推测用户没有明确表达的信息。
6. 新信息明确修改旧信息时，以新信息为准。
7. 使用简体中文。
8. 使用简洁条目。
9. 历史图片只能保留已经明确形成的文字结论，
   不得声称未来仍能查看原图片。
""".strip()

    if old_summary:

        summary_input = (
            "当前已有长期记忆摘要：\n\n"
            f"{old_summary}\n\n"
            "新的历史记录：\n\n"
            f"{conversation_text}\n\n"
            "请整合并输出新的长期记忆摘要。"
        )

    else:

        summary_input = (
            "以下是需要整理的历史记录：\n\n"
            f"{conversation_text}\n\n"
            "请生成长期记忆摘要。"
        )

    new_summary = client.chat(
        user_message=summary_input,
        system_prompt=summary_system_prompt,
        history=None
    )

    summarized_count = (
        memory.get_summarized_message_count()
        + len(old_messages)
    )

    memory.update_summary(
        new_summary=new_summary,
        summarized_message_count=summarized_count
    )


# ==========================================
# 12. 私有知识库检索
# ==========================================

def retrieve_private_knowledge(user_message):

    if not user_message:

        return ""

    user_message = user_message.strip()

    if not user_message:

        return ""

    # 第一优先：本地私有向量数据库（语义相似度检索）
    try:

        db = get_vector_db()

        if db is not None:

            vector_context = db.build_context(
                query=user_message,
                top_k=3,
                min_score=0.05
            )

            if vector_context:

                return vector_context

    except Exception as error:

        print(
            "向量数据库检索失败（回退 TF-IDF 知识库）：",
            error
        )

    # 回退：原有 TF-IDF 知识库（保证功能永远可用）
    try:

        return knowledge_base.build_context(
            query=user_message,
            top_k=3,
            min_score=0.05
        )

    except Exception as error:

        print(
            "私有知识库检索失败：",
            error
        )

        return ""


# ==========================================
# 12.5 失败信息分类（拒绝 / 真错误）
# ==========================================

MODEL_REJECTED_CLASS_NAME = "ModelContentRejected"


def format_model_failure(error):
    """把发送失败分成两类显示：上游内容审核拦截 / 真正的程序错误。"""

    name = type(error).__name__
    text = str(error)

    if name == MODEL_REJECTED_CLASS_NAME or "content_check" in text:

        return (
            "（本次请求被拒绝，不是程序崩溃）\n\n"
            "原因：上游模型服务的内容审核拦截了这条请求"
            "（content_check_rejected）。\n"
            "上游只返回了拦截结论，没有告诉本程序具体是哪一句触发的，"
            "本程序也无法查询或推翻它的判定。\n\n"
            "本程序没有替你执行被拦截的内容；你的输入没有被改动。\n\n"
            "可以试试：\n"
            "1. 换一种说法重新提交这条请求；\n"
            "2. 把请求拆小，只保留其中最核心的一段；\n"
            "3. 如果是误判，把同一问题改成更中性的表述。"
        )

    return f"程序运行失败：\n{text}"


# ==========================================
# 13. 发送消息
# ==========================================

def send_message(
    user_message,
    image_files,
    url_result=None
):

    user_message = (
        user_message
        or ""
    )

    image_files = normalize_image_files(
        image_files
    )

    # ======================================
    # A. 输入检查
    # ======================================

    if (
        not user_message.strip()
        and not image_files
    ):

        return (
            "请输入文字或上传图片后再发送。",
            None,
            [],
            [],
            "尚未选择图片。",
            "当前字符数：0/500",
            "等待输入...",
            "当前回答策略：等待识别...",
            build_memory_status()
        )

    if len(user_message) > 500:

        try:

            parsed = parse_user_input(
                user_message
            )

            parser_preview = (
                format_parse_preview(
                    parsed
                )
            )

            strategy_preview = (
                build_strategy_preview(
                    parsed
                )
            )

        except Exception:

            parser_preview = (
                "需求解析失败。"
            )

            strategy_preview = (
                "当前回答策略：无法识别"
            )

        return (
            "输入内容超过500字，请缩短后重新发送。",
            user_message,
            image_files,
            image_files,
            "图片尚未处理。",
            f"当前字符数：{len(user_message)}/500",
            parser_preview,
            strategy_preview,
            build_memory_status()
        )

    if len(image_files) > 5:

        return (
            "单次最多上传5张图片，请删除多余图片后重新发送。",
            user_message,
            image_files,
            image_files[:5],
            "图片数量超过限制。",
            f"当前字符数：{len(user_message)}/500",
            "等待重新提交...",
            "当前回答策略：等待识别...",
            build_memory_status()
        )

    try:

        # ==================================
        # B. 处理上传图片
        # ==================================

        image_results = []
        image_context = ""

        image_status = (
            "本轮没有上传图片。"
        )

        model_image_paths = []

        if image_files:

            (
                image_results,
                image_status,
                image_context
            ) = process_uploaded_images(
                image_files
            )

            model_image_paths = [
                result["file_path"]
                for result in image_results
                if result.get(
                    "file_path"
                )
            ]

        # ==================================
        # C. 解析用户需求
        # ==================================

        if user_message.strip():

            parsed = parse_user_input(
                user_message
            )

            parser_context = (
                build_parser_context(
                    parsed
                )
            )

            parser_preview = (
                format_parse_preview(
                    parsed
                )
            )

            strategy_preview = (
                build_strategy_preview(
                    parsed
                )
            )

            task_type = parsed.get(
                "task_type",
                "一般问答"
            )

        else:

            image_default_request = (
                "请分析我上传的图片。"
            )

            parsed = parse_user_input(
                image_default_request
            )

            parser_context = (
                build_parser_context(
                    parsed
                )
            )

            parser_preview = (
                "主任务：图片分析\n"
                f"已上传图片：{len(model_image_paths)} 张\n"
                "模型将直接读取图片内容。"
            )

            strategy_preview = (
                "当前回答策略：图片分析"
            )

            task_type = (
                parsed.get(
                    "task_type",
                    "知识解释"
                )
            )

        # ==================================
        # D. 获取回答策略
        # ==================================

        task_strategy = (
            get_task_strategy(
                task_type
            )
        )

        # ==================================
        # E. 获取长期记忆
        # ==================================

        memory_context = (
            memory.build_summary_context()
        )

        # ==================================
        # F. 检索私有知识库
        # ==================================

        knowledge_context = (
            retrieve_private_knowledge(
                user_message
            )
        )

        # ==================================
        # G. 合并系统上下文
        # ==================================

        extra_context_parts = [
            parser_context,
            (
                "以下是本次任务应采用的回答策略：\n"
                f"{task_strategy}"
            )
        ]

        if memory_context:

            extra_context_parts.append(
                memory_context
            )

        if knowledge_context:

            extra_context_parts.append(
                (
                    "以下是本轮根据用户问题从"
                    "本地私有知识库检索得到的内容：\n\n"
                    f"{knowledge_context}\n\n"
                    "知识库使用规则：\n"
                    "1. 当用户问题涉及这些知识片段时，"
                    "应优先依据知识库回答。\n"
                    "2. 不得把知识库没有提供的内容"
                    "伪装成知识库事实。\n"
                    "3. 如果知识库内容与用户本轮明确提供的信息"
                    "发生冲突，以用户本轮明确说明为准。\n"
                    "4. 不需要向用户展示检索分数、向量或内部流程，"
                    "除非用户明确询问。"
                )
            )

        # ==================================
        # G2. 用户提供的链接正文
        # ==================================

        if url_result:

            url_context = build_url_context(
                url_result
            )

            if url_context:

                extra_context_parts.append(
                    url_context
                )

            else:

                extra_context_parts.append(
                    "用户本轮提供了一个链接，"
                    "但系统没有抓到正文"
                    f"（原因：{url_result.get('error') or '未知'}）。\n"
                    "不要假装阅读过这个网页，也不要编造网页内容。"
                    "如果用户的问题依赖这个网页，"
                    "请说明抓取失败，并建议用户改贴正文"
                    "或换一个可访问的链接。"
                )

        # ==================================
        # H. 历史图片记忆边界
        # ==================================

        extra_context_parts.append(
            (
                "关于历史图片的规则：\n"
                "当前模型只能直接查看本轮通过视觉输入"
                "实际提供的图片。"
                "如果历史对话提到以前上传过图片，"
                "但本轮没有再次提供那些图片，"
                "则不得声称自己仍然能够查看旧图片像素。"
                "可以使用历史对话中已经明确形成的文字结论，"
                "但不得重新观察、重新识别或重新推断旧图片。"
                "如果用户的新问题必须依赖旧图片中的"
                "具体视觉细节，应简洁地请用户重新上传对应图片。"
            )
        )

        # ==================================
        # I. 当前图片上下文
        # ==================================

        if image_context:

            extra_context_parts.append(
                (
                    "用户本轮上传了图片。"
                    "图片已经完成格式校验和本地处理，"
                    "并将作为视觉输入直接发送给模型。\n\n"
                    "图片基础信息如下：\n"
                    f"{image_context}\n\n"
                    "请以实际接收到的图片像素内容为主要依据"
                    "完成用户任务。"
                    "不得仅根据文件名称、格式或尺寸"
                    "推测图片内容。"
                    "如果某些视觉细节无法可靠辨认，"
                    "应明确说明无法确定，不得编造。"
                )
            )

        extra_context = (
            "\n\n".join(
                extra_context_parts
            )
        )

        # ==================================
        # J. 构建系统提示词
        # ==================================

        system_prompt = (
            build_system_prompt(
                extra_instructions=extra_context
            )
        )

        # ==================================
        # K. 获取最近10轮历史
        # ==================================

        history = memory.get_messages(
            max_exchanges=10
        )

        # ==================================
        # L. 构建本轮用户消息
        # ==================================

        if user_message.strip():

            actual_user_message = (
                user_message.strip()
            )

        else:

            actual_user_message = (
                "请分析我上传的图片。"
            )

        if model_image_paths:

            actual_user_message += (
                "\n\n"
                f"本轮同时上传了 "
                f"{len(model_image_paths)} 张图片。"
                "请结合这些图片的实际内容完成上述任务。"
            )

        # ==================================
        # M. 调用模型
        # ==================================

        answer = client.chat(
            user_message=actual_user_message,
            system_prompt=system_prompt,
            history=history,
            image_paths=model_image_paths
        )

        # ==================================
        # N. 构造适合写入记忆的内容
        # ==================================

        memory_user_message = (
            build_memory_user_message(
                user_message=user_message,
                image_count=len(
                    model_image_paths
                )
            )
        )

        memory_answer = (
            sanitize_memory_content(
                answer
            )
        )

        # ==================================
        # O. 保存问答
        # ==================================

        memory.add_exchange(
            memory_user_message,
            memory_answer
        )

        # ==================================
        # P. 更新长期摘要
        # ==================================

        try:

            update_long_term_summary()

        except Exception as summary_error:

            print(
                "长期记忆摘要更新失败：",
                summary_error
            )

        # ==================================
        # Q. 返回网页
        # ==================================

        return (
            answer,
            None,
            [],
            [],
            image_status,
            "当前字符数：0/500",
            "等待输入...",
            "当前回答策略：等待识别...",
            build_memory_status()
        )

    except Exception as error:

        print(
            "消息处理失败：",
            error
        )

        if user_message.strip():

            try:

                parsed = parse_user_input(
                    user_message
                )

                parser_preview = (
                    format_parse_preview(
                        parsed
                    )
                )

                strategy_preview = (
                    build_strategy_preview(
                        parsed
                    )
                )

            except Exception:

                parser_preview = (
                    "需求解析失败。"
                )

                strategy_preview = (
                    "当前回答策略：无法识别"
                )

        elif image_files:

            parser_preview = (
                "图片任务处理失败。"
            )

            strategy_preview = (
                "当前回答策略：图片分析"
            )

        else:

            parser_preview = (
                "消息处理失败。"
            )

            strategy_preview = (
                "当前回答策略：等待识别"
            )

        return (
            format_model_failure(error),
            user_message,
            image_files,
            image_files,
            f"处理失败：{error}",
            f"当前字符数：{len(user_message)}/500",
            parser_preview,
            strategy_preview,
            build_memory_status()
        )


# ==========================================
# 14. 清空会话
# ==========================================

def clear_conversation():

    try:

        memory.clear()

        return (
            "",
            None,
            [],
            [],
            "尚未选择图片。",
            "当前字符数：0/500",
            "等待输入...",
            "当前回答策略：等待识别...",
            build_memory_status()
        )

    except Exception as error:

        print(
            "清空会话失败：",
            error
        )

        return (
            f"清空失败：\n{error}",
            None,
            [],
            [],
            "尚未选择图片。",
            "当前字符数：0/500",
            "等待输入...",
            "当前回答策略：等待识别...",
            build_memory_status()
        )


# ==========================================


# ==========================================
# 15. 创建网页（第 10 步：标签改彩色 + 清掉深色块底 + 重点文字放大）
# ==========================================
#
# 这一块只负责「长什么样」和「什么时候转圈」，业务逻辑一行没动：
#   update_input_info / update_image_preview / send_message / clear_conversation
#   仍然是前面第 4~14 段里那些函数，签名和返回值都不变。
#
# 本轮只改外观，三件事：
#   1. 不再「灰字黑底」：
#      - 标签文字（AI回答 / 输入你的问题 / 需求识别预览 / 回答策略 /
#        粘贴链接 / 选择图片 / 图片预览 / 链接抓取状态 / 图片处理状态）
#        从灰色改成彩色：左栏淡蓝、右栏淡绿、两个状态框淡红。
#      - Gradio 默认给每个 block（输入框、上传框、画廊）铺的深色底
#        全部改成透明，所以标签下面不会再是黑底。
#   2. 重点文字放大两档：记忆状态 14px → 18px；栏目标题 → 20px；
#      AI 回答正文 15px → 16px（行距同时放大）。
#   3. 三个颜色集中在 15.3.0 一节，想整体换色只改那 3 行。

import base64
import inspect


# ---------- 15.1 背景图 ----------

ASSETS_DIR = Path(__file__).resolve().parent / "assets"

BACKGROUND_NAMES = ("bg.jpg", "bg.jpeg", "bg.png", "bg.webp")

BACKGROUND_MIME = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp"
}

FALLBACK_BACKGROUND = (
    "radial-gradient(circle at 18% 12%, "
    "#2a3a58 0%, #161d2b 45%, #0b0f18 100%)"
)


def find_background_image():

    for name in BACKGROUND_NAMES:

        path = ASSETS_DIR / name

        if path.is_file():

            return path

    return None

def build_background_layer():

    path = find_background_image()

    if path is None:

        print(
            "未找到 assets/bg.jpg / bg.jpeg / bg.png / bg.webp，"
            "背景先用内置渐变；放一张图进去就会自动换成那张图。"
        )

        return FALLBACK_BACKGROUND

    print("背景图已载入：" + str(path))

    encoded = base64.b64encode(path.read_bytes()).decode("ascii")

    mime = BACKGROUND_MIME.get(path.suffix.lower(), "image/jpeg")

    return 'url("data:' + mime + ";base64," + encoded + '")'


# ---------- 15.2 等待转圈用的两段 HTML ----------

SPINNER_IDLE = '<div class="ai-spinner-box"></div>'

SPINNER_ON = (
    '<div class="ai-spinner-box is-loading">'
    '<span class="ai-spinner"></span>'
    '<span class="ai-spinner-text">正在生成回答，请稍候……</span>'
    "</div>"
)


def show_spinner():
    """点发送时立刻点亮转圈。"""

    return SPINNER_ON

def hide_spinner():
    """回答结束（或失败）后收起转圈。"""

    return SPINNER_IDLE


# ---------- 15.3 样式 ----------

APP_CSS = """
/* ============================================================
   15.3.0 换色开关：只改下面 3 行，全站标签颜色一起变
   命名含义：
     --label-blue  左栏（AI 输出侧）标签文字
     --label-green 右栏（用户输入侧）标签文字
     --label-red   两个状态框（链接抓取状态 / 图片处理状态）标签文字
   说明：卡片底色是浅米灰，所以这里给的是「淡而有字重」的蓝/绿/红，
        再淡就会糊在底色上看不清。想更淡，把三个色值一起调浅即可。
   ============================================================ */
.gradio-container {
    --label-blue:  #3a6fbf;
    --label-green: #2c8253;
    --label-red:   #b64a44;

    /* ---- 以下是配合上面的工作变量，一般不用动 ---- */
    --card-bg:  rgba(233, 230, 222, 0.94);
    --field-bg: #f7f5ef;
    --card-text: #2b3542;
    /* AI 回答正文的颜色：也按「不灰」的要求改成蓝，
       但要能长时间阅读，所以比标签蓝稍深一档（浅到 #6fa3e0 会读不清） */
    --answer-text: #2e66b4;

    /* 关键：把 Gradio 默认的深色块底 / 深色标签底全部改透明。
       不改这三行，标签就会落在黑底上，变成「灰字黑底」。 */
    --block-background-fill: transparent !important;
    --panel-background-fill: transparent !important;
    --block-label-background-fill: transparent !important;
    --block-label-border-color: transparent !important;
    --block-title-background-fill: transparent !important;
    --block-title-border-color: transparent !important;
    --input-background-fill: #f7f5ef !important;
    /* 再补三层兜底：不同 Gradio 版本给「块底」起的变量名不完全一样，
       这三个也写成透明/浅色，总能命中其中一个 */
    --background-fill-primary: transparent !important;
    --background-fill-secondary: transparent !important;
    --border-color-primary: rgba(120, 130, 145, 0.30) !important;

    --block-label-text-color: #3a6fbf !important;
    --block-title-text-color: #2b3542 !important;
    --block-info-text-color: #5a6472 !important;
    --input-placeholder-color: #7b8798 !important;
    --body-text-color-subdued: #5a6472 !important;
    --body-text-color: #2b3542 !important;
    --input-text-color: #2b3542 !important;
}

/* ============================================================
   15.3.1 页面基底：背景图 + 半透明遮罩
   ============================================================ */
.gradio-container {
    background-image:
        linear-gradient(rgba(10, 14, 24, 0.56), rgba(10, 14, 24, 0.80)),
        __BACKGROUND__ !important;
    background-size: cover, cover !important;
    background-position: center, center !important;
    background-repeat: no-repeat, no-repeat !important;
    background-attachment: fixed, fixed !important;
    padding: 24px 32px 40px 32px !important;
    max-width: 100% !important;
    font-family: "Segoe UI", "Microsoft YaHei", "PingFang SC", sans-serif;
}

/* ============================================================
   15.3.2 顶部标题（在深色背景上，保持白色）
   ============================================================ */
#app-header { text-align: center; margin-bottom: 10px; }
#app-header h1 {
    margin: 0 0 2px 0;
    color: #ffffff !important;
    letter-spacing: 3px;
    text-shadow: 0 3px 16px rgba(0, 0, 0, 0.55);
}
#app-header p {
    margin: 0;
    color: rgba(255, 255, 255, 0.86) !important;
    letter-spacing: 1px;
}

/* ============================================================
   15.3.3 左右两栏卡片：暖米灰，不刺眼
   ============================================================ */
.glass-card {
    align-self: stretch;
    background: var(--card-bg) !important;
    border: 1px solid rgba(255, 255, 255, 0.55) !important;
    border-radius: 18px !important;
    box-shadow: 0 14px 38px rgba(0, 0, 0, 0.28) !important;
    padding: 16px 16px 12px 16px !important;
    backdrop-filter: blur(14px);
}

/* 栏目主标题：左右各用自己的颜色，字号放大到 20px */
.glass-card .col-title h3 {
    margin: 0 0 8px 0 !important;
    padding-left: 10px;
    font-size: 20px !important;
    letter-spacing: 1px;
}
.glass-left .col-title h3 {
    border-left: 4px solid var(--label-blue);
    color: var(--label-blue) !important;
}
.glass-right .col-title h3 {
    border-left: 4px solid var(--label-green);
    color: var(--label-green) !important;
}

/* 卡片内普通文字（不含 label / 标签 span，标签颜色在 15.3.5 单独管） */
.glass-card p, .glass-card div, .glass-card li,
.glass-card h1, .glass-card h2, .glass-card h3,
.glass-card h4, .glass-card h5, .glass-card h6,
.glass-card strong, .glass-card blockquote,
.glass-card table, .glass-card code {
    color: var(--card-text) !important;
}

/* 兜底：卡片里任何没被单独指定颜色的文字，一律是深色。
   这条放在所有「彩色标签」规则之前，标签颜色在后面会覆盖它；
   它的作用只是防止某个 Gradio 版本把某处文字画成浅灰。 */
.glass-card, .glass-card * {
    color: var(--card-text) !important;
}

/* ============================================================
   15.3.4 清掉所有深色块底（这是「灰字黑底」的根因）
   Gradio 会给每个 block / wrap / panel 单独铺一层深色背景，
   只改卡片底色管不到它们，必须逐个清成透明。
   ============================================================ */
.glass-card .block,
.glass-card .form,
.glass-card .panel,
.glass-card .wrap,
.glass-card .styler,
.glass-card .container,
.glass-card .secondary-wrap,
.glass-card fieldset {
    background: transparent !important;
    box-shadow: none !important;
}
.glass-card .block {
    border: none !important;
}

/* ============================================================
   15.3.5 标签文字：彩色、加粗、放大到 15px，不再是灰字
   ============================================================ */
.glass-card label,
.glass-card .block > label,
.glass-card .block > label > span,
.glass-card span[data-testid="block-label"],
.glass-card .block-label {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    font-size: 15px !important;
    font-weight: 600 !important;
    letter-spacing: 0.4px;
}

/* 左栏（AI 输出侧）：AI回答 / 记忆状态 → 淡蓝 */
.glass-left label,
.glass-left .block > label,
.glass-left .block > label > span,
.glass-left span[data-testid="block-label"],
.glass-left .block-label {
    color: var(--label-blue) !important;
}

/* 右栏（用户输入侧）：输入你的问题 / 需求识别预览 / 回答策略 /
   粘贴链接 / 选择图片 / 图片预览 → 淡绿 */
.glass-right label,
.glass-right .block > label,
.glass-right .block > label > span,
.glass-right span[data-testid="block-label"],
.glass-right .block-label {
    color: var(--label-green) !important;
}

/* 两个状态框的标签单独改成淡红（它们更要被看见） */
#url-status label, #url-status label span,
#url-status span[data-testid="block-label"],
#image-status label, #image-status label span,
#image-status span[data-testid="block-label"] {
    color: var(--label-red) !important;
}

/* ============================================================
   15.3.6 输入区域：米白底 + 柔和深字
   ============================================================ */
.glass-card textarea,
.glass-card input {
    color: #22303f !important;
    background: var(--field-bg) !important;
    border: 1px solid rgba(120, 130, 145, 0.30) !important;
    border-radius: 12px !important;
    line-height: 1.75 !important;
    font-size: 15px !important;
}
.glass-card textarea::placeholder,
.glass-card input::placeholder {
    color: #7b8798 !important;
}

/* AI 回答框（含回答正文 / 节选）：底色米白，字色改成蓝（不再用深灰），
   字号 16px、行距 1.85 —— 回答是主要阅读内容，所以只加深一档保证可读 */
#ai-output textarea {
    height: 480px !important;
    background: #f9f7f2 !important;
    color: var(--answer-text) !important;
    font-size: 16px !important;
    line-height: 1.85 !important;
}

/* 用户输入框 */
#user-input textarea { height: 160px !important; }

/* 链接输入框 */
#url-input textarea { height: 62px !important; font-size: 14px !important; }

/* 需求识别预览 / 回答策略：只读小框，内容跟右栏绿色一致（不用灰/深灰） */
#parser-preview textarea,
#strategy-preview textarea {
    background: #f7f5ef !important;
    color: #22643f !important;
    font-size: 14.5px !important;
}

/* 两个状态框：淡红底 + 淡红字，和普通输入框区分开 */
#url-status textarea,
#image-status textarea {
    background: #fbf3f2 !important;
    color: #8a3b36 !important;
    font-size: 14.5px !important;
}

/* 字符数：跟随右栏绿色 */
#char-count, #char-count p, #char-count span, #char-count div {
    color: var(--label-green) !important;
    font-size: 15px !important;
    font-weight: 600 !important;
}

/* ============================================================
   15.3.7 重点文字放大两档：记忆状态 14px → 18px
   ============================================================ */
#memory-status {
    margin-top: 10px !important;
    padding: 10px 12px !important;
    border-left: 4px solid var(--label-blue) !important;
    background: rgba(58, 111, 191, 0.07) !important;
    border-radius: 10px !important;
}
#memory-status,
#memory-status p,
#memory-status span,
#memory-status div,
#memory-status strong,
#memory-status li,
#memory-status code {
    color: var(--label-blue) !important;
    font-size: 18px !important;
    line-height: 1.9 !important;
    font-weight: 600 !important;
}

/* ============================================================
   15.3.8 图片上传区 / 画廊：清掉深底 + 绿色虚线框
   ============================================================ */
#image-files .wrap {
    background: rgba(44, 130, 83, 0.05) !important;
    border: 1px dashed rgba(44, 130, 83, 0.42) !important;
    border-radius: 12px !important;
}
#image-files .wrap,
#image-files .wrap * {
    color: var(--label-green) !important;
}

#image-gallery .grid-wrap,
#image-gallery .gallery,
#image-gallery .wrap {
    background: rgba(44, 130, 83, 0.04) !important;
    border-radius: 12px !important;
}

/* ============================================================
   15.3.9 等待转圈
   ============================================================ */
#ai-spinner {
    margin: 2px 0 4px 0 !important;
    padding: 0 !important;
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
}
.ai-spinner-box {
    display: flex;
    align-items: center;
    gap: 10px;
    height: 28px;
    opacity: 0;
    transition: opacity 0.18s ease;
}
.ai-spinner-box.is-loading { opacity: 1; }
.ai-spinner {
    display: inline-block;
    width: 18px;
    height: 18px;
    border: 3px solid rgba(58, 111, 191, 0.22);
    border-top-color: var(--label-blue);
    border-radius: 50%;
    animation: ai-spin 0.85s linear infinite;
}
@keyframes ai-spin {
    from { transform: rotate(0deg); }
    to { transform: rotate(360deg); }
}
.ai-spinner-text {
    color: var(--label-blue) !important;
    font-size: 14px;
    letter-spacing: 0.5px;
}

/* ============================================================
   15.3.10 按钮
   ============================================================ */
#send-btn button {
    background: linear-gradient(135deg, #4a78d0, #6e5bc4) !important;
    border: none !important;
    font-weight: 600;
    letter-spacing: 1px;
}
#send-btn button, #send-btn button * { color: #ffffff !important; }

#preview-btn button {
    background: rgba(44, 130, 83, 0.10) !important;
    border: 1px solid rgba(44, 130, 83, 0.45) !important;
}
#preview-btn button, #preview-btn button * { color: var(--label-green) !important; }

#clear-btn button {
    background: rgba(246, 244, 238, 0.98) !important;
    border: 1px solid rgba(120, 130, 145, 0.35) !important;
}
#clear-btn button, #clear-btn button * { color: #2b3542 !important; }

/* 隐藏 Gradio 自带页脚 */
footer { display: none !important; }
"""

APP_CSS = APP_CSS.replace("__BACKGROUND__", build_background_layer())

print("标签配色：左栏蓝 #3a6fbf / 右栏绿 #2c8253 / 状态红 #b64a44（第 10 步样式已生效）")


# ---------- 15.4 链接输入 ----------

def preview_url(url_text):
    """点「抓取链接正文」时调用：只抓取 + 显示状态，不发消息。"""

    url_text = (url_text or "").strip()

    if not url_text:

        return "还没有填写链接。"

    return format_url_status(load_url(url_text))

def send_with_url(user_message, image_files, url_text):

    url_text = (url_text or "").strip()

    target = url_text
    source = "链接输入框"

    if not target:

        auto_url = extract_first_url(user_message)

        if auto_url:

            target = auto_url
            source = "从消息文字里自动识别"

    url_result = None
    url_status_text = "尚未提供链接。"

    if target:

        # load_url 内部有 10 分钟缓存，
        # 所以先点「抓取链接正文」再点「发送」不会重复请求。
        url_result = load_url(target)

        url_status_text = format_url_status(url_result)

        if url_result.get("ok"):

            url_status_text = "（来源：" + source + "）\n" + url_status_text

        if (
            url_result.get("ok")
            and not (user_message or "").strip()
            and not normalize_image_files(image_files)
        ):

            user_message = "请阅读我提供的链接，并总结主要内容。"

    result = send_message(user_message, image_files, url_result)

    return tuple(result) + ("", url_status_text)

def clear_all():

    result = clear_conversation()

    return tuple(result) + ("", "尚未提供链接。")


# ---------- 15.5 界面 ----------

with gr.Blocks(title="Personal AI Agent") as demo:

    with gr.Column(elem_id="app-header"):

        gr.Markdown("# Personal AI Agent")

        gr.Markdown("个人智能助手 | 多模态个人智能体")

    with gr.Row():

        # ---------- 左栏：AI 输出（标签淡蓝） ----------
        with gr.Column(scale=1, elem_classes=["glass-card", "glass-left"]):

            gr.Markdown("### AI 输出", elem_classes="col-title")

            ai_output = gr.Textbox(
                label="AI回答",
                lines=22,
                interactive=False,
                elem_id="ai-output"
            )

            # 等待转圈就放在 AI 输出框正下方
            answer_spinner = gr.HTML(
                value=SPINNER_IDLE,
                elem_id="ai-spinner"
            )

            # 记忆状态属于重点文字：18px + 淡蓝（见 15.3.7）
            memory_status = gr.Markdown(
                value=build_memory_status(),
                elem_id="memory-status"
            )

        # ---------- 右栏：人类输入（标签淡绿） ----------
        with gr.Column(scale=1, elem_classes=["glass-card", "glass-right"]):

            gr.Markdown("### 用户输入", elem_classes="col-title")

            user_input = gr.Textbox(
                label="输入你的问题",
                placeholder="请输入问题，最多500字……",
                lines=8,
                max_length=500,
                elem_id="user-input"
            )

            char_count = gr.Markdown(
                "当前字符数：0/500",
                elem_id="char-count"
            )

            parser_preview = gr.Textbox(
                label="需求识别预览",
                lines=5,
                interactive=False,
                value="等待输入...",
                elem_id="parser-preview"
            )

            strategy_preview = gr.Textbox(
                label="回答策略",
                lines=1,
                interactive=False,
                value="当前回答策略：等待识别...",
                elem_id="strategy-preview"
            )

            gr.Markdown("### 链接输入", elem_classes="col-title")

            url_input = gr.Textbox(
                label="粘贴链接",
                placeholder="https://…… 网页地址，或本地 .txt / .html 文件路径",
                lines=2,
                elem_id="url-input"
            )

            with gr.Row():

                preview_button = gr.Button(
                    "抓取链接正文",
                    elem_id="preview-btn"
                )

            url_status = gr.Textbox(
                label="链接抓取状态",
                value="尚未提供链接。",
                lines=6,
                interactive=False,
                elem_id="url-status"
            )

            gr.Markdown("### 图片上传", elem_classes="col-title")

            image_files = gr.File(
                label="选择图片（最多5张）",
                file_count="multiple",
                file_types=["image"],
                type="filepath",
                elem_id="image-files"
            )

            image_gallery = gr.Gallery(
                label="图片预览",
                columns=3,
                height=220,
                object_fit="contain",
                preview=True,
                elem_id="image-gallery"
            )

            image_status = gr.Textbox(
                label="图片处理状态",
                value="尚未选择图片。",
                lines=6,
                interactive=False,
                elem_id="image-status"
            )

            with gr.Row():

                send_button = gr.Button(
                    "发送",
                    variant="primary",
                    elem_id="send-btn"
                )

                clear_button = gr.Button("清空", elem_id="clear-btn")

    # ---------- 15.6 事件绑定 ----------
    # show_progress：hidden 去掉那层“x 秒 / 20 秒”的耗时遮罩；
    # minimal 只保留一个小转圈。真正的大转圈是上面那个 ai-spinner。

    user_input.change(
        fn=update_input_info,
        inputs=user_input,
        outputs=[char_count, parser_preview, strategy_preview],
        show_progress="hidden"
    )

    preview_button.click(
        fn=preview_url,
        inputs=[url_input],
        outputs=[url_status],
        show_progress="hidden"
    )

    image_files.change(
        fn=update_image_preview,
        inputs=image_files,
        outputs=[image_gallery, image_status],
        show_progress="hidden"
    )

    SEND_OUTPUTS = [
        ai_output,
        user_input,
        image_files,
        image_gallery,
        image_status,
        char_count,
        parser_preview,
        strategy_preview,
        memory_status,
        url_input,
        url_status
    ]

    CLEAR_OUTPUTS = list(SEND_OUTPUTS)

    # 链式：点亮转圈 -> 真正发送 -> 收起转圈
    _send_event = send_button.click(
        fn=show_spinner,
        inputs=None,
        outputs=[answer_spinner],
        show_progress="hidden"
    )

    _then_send = getattr(_send_event, "then", None)

    if callable(_then_send):

        _send_done = _then_send(
            fn=send_with_url,
            inputs=[user_input, image_files, url_input],
            outputs=SEND_OUTPUTS,
            show_progress="minimal"
        )

        _then_hide = getattr(_send_done, "then", None)

        if callable(_then_hide):

            _then_hide(
                fn=hide_spinner,
                inputs=None,
                outputs=[answer_spinner],
                show_progress="hidden"
            )

        else:

            print(
                "警告：当前 Gradio 不支持事件链 .then()，"
                "进度圈可能不会自动收起。"
            )

    else:

        print(
            "警告：当前 Gradio 不支持事件链 .then()，已退回单段绑定，"
            "不显示等待转圈。"
        )

        send_button.click(
            fn=send_with_url,
            inputs=[user_input, image_files, url_input],
            outputs=SEND_OUTPUTS,
            show_progress="minimal"
        )

    _clear_event = clear_button.click(
        fn=clear_all,
        inputs=None,
        outputs=CLEAR_OUTPUTS,
        show_progress="hidden"
    )

    _then_clear_hide = getattr(_clear_event, "then", None)

    if callable(_then_clear_hide):

        _then_clear_hide(
            fn=hide_spinner,
            inputs=None,
            outputs=[answer_spinner],
            show_progress="hidden"
        )


# ==========================================
# 16. 启动程序
# ==========================================

def launch_app():

    kwargs = {}

    try:
        params = inspect.signature(demo.launch).parameters
    except (TypeError, ValueError):
        params = {}

    if "css" in params:
        kwargs["css"] = APP_CSS
        print("样式注入方式：launch(css=...)（Gradio 6 的正确写法）")
    else:
        print(
            "警告：当前 Gradio 的 launch() 不接受 css，样式可能不生效，"
            "请把 gradio 版本号告诉我。"
        )

    demo.launch(**kwargs)


if __name__ == "__main__":

    launch_app()