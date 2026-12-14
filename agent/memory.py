import json
from datetime import datetime
from pathlib import Path


class ConversationMemory:
    """
    Personal AI Agent 会话记忆管理模块。

    功能：
    1. JSON 持久化保存全部对话
    2. 程序启动后自动恢复历史
    3. 保存完整 user / assistant 问答
    4. 支持清空全部记忆
    5. 发送给模型时只保留最近若干轮原始对话
    6. 对更早的历史生成长期摘要
    7. JSON 中始终保留原始完整历史，不因摘要而删除
    """

    def __init__(self, file_path=None):
        # ==========================================
        # 1. 项目路径
        # ==========================================

        project_root = (
            Path(__file__)
            .resolve()
            .parent
            .parent
        )

        if file_path is None:
            file_path = (
                project_root
                / "data"
                / "sessions"
                / "current_session.json"
            )

        self.file_path = Path(file_path)

        # ==========================================
        # 2. 会话基础信息
        # ==========================================

        self.session_id = "local-default"

        self.created_at = (
            datetime.now()
            .astimezone()
            .isoformat(timespec="seconds")
        )

        # 全部原始消息
        self.messages = []

        # 长期记忆摘要
        self.summary = ""

        # 已经被长期摘要覆盖的消息数量
        self.summarized_message_count = 0

        # ==========================================
        # 3. 加载已有会话
        # ==========================================

        self._load()

    # ==============================================
    # 4. 加载 JSON
    # ==============================================

    def _load(self):
        if not self.file_path.exists():
            return

        try:
            data = json.loads(
                self.file_path.read_text(
                    encoding="utf-8"
                )
            )

            if not isinstance(data, dict):
                raise ValueError(
                    "会话文件格式不正确。"
                )

            messages = data.get(
                "messages",
                []
            )

            if not isinstance(messages, list):
                raise ValueError(
                    "messages 必须是列表。"
                )

            for message in messages:
                if (
                    not isinstance(message, dict)
                    or message.get("role")
                    not in ("user", "assistant")
                    or not isinstance(
                        message.get("content"),
                        str
                    )
                ):
                    raise ValueError(
                        "会话消息格式不正确。"
                    )

            self.messages = messages

            self.session_id = data.get(
                "session_id",
                "local-default"
            )

            self.created_at = data.get(
                "created_at",
                self.created_at
            )

            summary = data.get(
                "summary",
                ""
            )

            if not isinstance(summary, str):
                summary = ""

            self.summary = summary

            summarized_count = data.get(
                "summarized_message_count",
                0
            )

            if not isinstance(
                summarized_count,
                int
            ):
                summarized_count = 0

            if summarized_count < 0:
                summarized_count = 0

            if summarized_count > len(
                self.messages
            ):
                summarized_count = 0

            self.summarized_message_count = (
                summarized_count
            )

        except (
            OSError,
            json.JSONDecodeError,
            ValueError
        ) as error:

            raise RuntimeError(
                f"读取会话记忆失败：{error}\n"
                f"文件位置：{self.file_path}"
            ) from error

    # ==============================================
    # 5. 保存 JSON
    # ==============================================

    def _save(self):
        self.file_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        data = {
            "session_id": self.session_id,

            "created_at": self.created_at,

            "updated_at": (
                datetime.now()
                .astimezone()
                .isoformat(timespec="seconds")
            ),

            "summary": self.summary,

            "summarized_message_count":
                self.summarized_message_count,

            # 始终保留全部原始历史
            "messages": self.messages
        }

        temp_path = (
            self.file_path
            .with_suffix(".json.tmp")
        )

        temp_path.write_text(
            json.dumps(
                data,
                ensure_ascii=False,
                indent=4
            ),
            encoding="utf-8"
        )

        temp_path.replace(
            self.file_path
        )

    # ==============================================
    # 6. 获取最近对话
    # ==============================================

    def get_messages(
        self,
        max_exchanges=10
    ):
        """
        获取发送给大模型的近期原始对话。

        默认最近10轮：
        10轮 = 20条 user / assistant 消息。

        JSON 中仍保存全部历史。
        """

        if max_exchanges is None:
            selected_messages = (
                self.messages
            )

        else:
            if (
                not isinstance(
                    max_exchanges,
                    int
                )
                or max_exchanges < 1
            ):
                raise ValueError(
                    "max_exchanges 必须是"
                    "大于等于1的整数，"
                    "或者设置为 None。"
                )

            max_messages = (
                max_exchanges * 2
            )

            selected_messages = (
                self.messages[
                    -max_messages:
                ]
            )

        return [
            message.copy()
            for message
            in selected_messages
        ]

    # ==============================================
    # 7. 获取长期摘要
    # ==============================================

    def get_summary(self):
        return self.summary.strip()

    # ==============================================
    # 8. 判断是否需要摘要
    # ==============================================

    def needs_summary(
        self,
        recent_exchanges=10,
        batch_exchanges=5
    ):
        """
        判断是否存在需要压缩的旧历史。

        recent_exchanges:
            始终保留多少轮原始对话。

        batch_exchanges:
            至少积累多少轮新的旧消息后，
            再执行一次摘要。

        默认：
            最近10轮原文保留。

            当有额外5轮旧对话
            等待摘要时，
            才执行一次摘要。

        这样不会每一轮都额外调用一次模型。
        """

        recent_messages = (
            recent_exchanges * 2
        )

        batch_messages = (
            batch_exchanges * 2
        )

        old_boundary = max(
            0,
            len(self.messages)
            - recent_messages
        )

        waiting_messages = (
            old_boundary
            - self.summarized_message_count
        )

        return (
            waiting_messages
            >= batch_messages
        )

    # ==============================================
    # 9. 获取待摘要旧消息
    # ==============================================

    def get_messages_for_summary(
        self,
        recent_exchanges=10
    ):
        """
        返回尚未进入长期摘要，
        且已经位于近期窗口之外的历史。
        """

        recent_messages = (
            recent_exchanges * 2
        )

        old_boundary = max(
            0,
            len(self.messages)
            - recent_messages
        )

        start = (
            self.summarized_message_count
        )

        if old_boundary <= start:
            return []

        return [
            message.copy()
            for message
            in self.messages[
                start:old_boundary
            ]
        ]

    # ==============================================
    # 10. 更新长期摘要
    # ==============================================

    def update_summary(
        self,
        new_summary,
        summarized_message_count
    ):
        """
        保存新的长期摘要。

        summarized_message_count 表示：
        从消息列表开头开始，
        已有多少条消息被摘要覆盖。
        """

        if not isinstance(
            new_summary,
            str
        ):
            raise ValueError(
                "new_summary 必须是字符串。"
            )

        if not isinstance(
            summarized_message_count,
            int
        ):
            raise ValueError(
                "summarized_message_count "
                "必须是整数。"
            )

        if (
            summarized_message_count < 0
            or summarized_message_count
            > len(self.messages)
        ):
            raise ValueError(
                "summarized_message_count "
                "超出有效范围。"
            )

        old_summary = self.summary

        old_count = (
            self.summarized_message_count
        )

        self.summary = (
            new_summary.strip()
        )

        self.summarized_message_count = (
            summarized_message_count
        )

        try:
            self._save()

        except Exception:
            self.summary = old_summary

            self.summarized_message_count = (
                old_count
            )

            raise

    # ==============================================
    # 11. 获取长期摘要上下文
    # ==============================================

    def build_summary_context(self):
        """
        构建可以加入 system prompt 的
        长期记忆文本。
        """

        summary = self.get_summary()

        if not summary:
            return ""

        return (
            "以下是根据较早历史对话整理的"
            "长期记忆摘要：\n"
            f"{summary}\n\n"
            "使用规则：\n"
            "1. 摘要仅用于帮助理解用户的长期上下文。\n"
            "2. 如果摘要与用户当前明确表述冲突，"
            "以当前用户表述为准。\n"
            "3. 不得根据摘要编造不存在的信息。"
        )

    # ==============================================
    # 12. 保存完整一轮问答
    # ==============================================

    def add_exchange(
        self,
        user_message,
        assistant_message
    ):
        if not isinstance(
            user_message,
            str
        ):
            raise ValueError(
                "user_message 必须是字符串。"
            )

        if not isinstance(
            assistant_message,
            str
        ):
            raise ValueError(
                "assistant_message 必须是字符串。"
            )

        self.messages.extend([
            {
                "role": "user",
                "content": user_message
            },
            {
                "role": "assistant",
                "content": assistant_message
            }
        ])

        try:
            self._save()

        except Exception:
            del self.messages[-2:]
            raise

    # ==============================================
    # 13. 清空全部记忆
    # ==============================================

    def clear(self):
        old_messages = self.messages

        old_summary = self.summary

        old_count = (
            self.summarized_message_count
        )

        self.messages = []

        self.summary = ""

        self.summarized_message_count = 0

        try:
            self._save()

        except Exception:
            self.messages = old_messages

            self.summary = old_summary

            self.summarized_message_count = (
                old_count
            )

            raise

    # ==============================================
    # 14. 调试状态
    # ==============================================

    def get_message_count(self):
        return len(
            self.messages
        )

    def get_exchange_count(self):
        return (
            len(self.messages) // 2
        )

    def get_summarized_message_count(self):
        return (
            self.summarized_message_count
        )