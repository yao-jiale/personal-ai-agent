"""
agent/api_client.py
Personal AI Agent 模型调用层

为什么这个文件里没有 if __name__ == "__main__" 的自测块：
Python 导入模块时要解析整个文件。只要文件末尾有任何一处缩进或粘贴问题，
即使那段代码永远不会执行，`from agent.api_client import APIClient` 也会直接报
IndentationError。自测不属于运行必需的代码，因此整体移除，需要时用
tools/test_api_client.py 单独跑。

这个文件提供的实际能力：
1. 超时默认 600 秒、默认不自动重试（可用 .env 里的 API_TIMEOUT 覆盖）。
2. 纯文本输入，或文本 + 本地图片（base64 内联为 image_url）。
3. 历史消息标准化（只接受 user / assistant，丢弃空内容）。
4. 网关非标准响应的三档处理：
   - 上游内容审核拦截        -> ModelContentRejected（app.py 显示为“被拒绝”）
   - 其它错误体              -> ModelResponseError（带错误码 + 原始内容）
   - SSE(data: {...}) / 裸 JSON 文本 -> 解析后照常取答案
5. content 为 str / list / dict 都能取文本；content 为空时回退 reasoning_content。
"""

import base64
import json
import mimetypes
import os

from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI


# ==========================================
# 1. 环境变量
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

ENV_FILE = PROJECT_ROOT / ".env"

load_dotenv(dotenv_path=ENV_FILE, override=False)


# ==========================================
# 2. 超时与重试
# ==========================================

DEFAULT_TIMEOUT_SECONDS = 600.0

MAX_RETRIES = 0


def _read_timeout():
    """读 .env 里的 API_TIMEOUT；非法值退回默认 600 秒，不抛异常。"""

    raw = (os.getenv("API_TIMEOUT") or "").strip()

    if not raw:
        return DEFAULT_TIMEOUT_SECONDS

    try:
        value = float(raw)
    except ValueError:
        print("API_TIMEOUT 不是数字，已按 " + str(DEFAULT_TIMEOUT_SECONDS) + " 秒处理：" + raw)
        return DEFAULT_TIMEOUT_SECONDS

    if value <= 0:
        return DEFAULT_TIMEOUT_SECONDS

    return value


REQUEST_TIMEOUT = _read_timeout()


# ==========================================
# 3. 异常类型
# ==========================================

class ModelContentRejected(RuntimeError):
    """上游内容审核拦截。不是程序错误，也不是模型答错，而是服务方前置审核拒收。"""

    def __init__(self, message="", code="", detail=""):
        super().__init__(message or "上游内容审核拦截了本次请求。")
        self.code = code
        self.detail = detail


class ModelResponseError(RuntimeError):
    """网关返回了错误，或返回了无法解析的内容（非审核类）。"""


# ==========================================
# 4. 小工具
# ==========================================

def _safe_get(obj, name, default=None):
    """openai 返回对象，网关出错时可能是 dict，两种都要能取。"""

    if obj is None:
        return default

    if isinstance(obj, dict):
        return obj.get(name, default)

    return getattr(obj, name, default)


def _dump_text(text, limit=1500):
    """截断后包成诊断块，绝不抛异常。"""

    if not isinstance(text, str):
        try:
            text = str(text)
        except Exception:
            text = "（无法转成字符串）"

    text = text.strip()

    if len(text) > limit:
        text = text[:limit] + "…（后面已截断）"

    return text


CONTENT_CHECK_MARKS = (
    "content_check",
    "sensitive content",
    "content policy",
    "content filter",
    "moderation",
    "内容审核",
    "敏感内容",
)


def _looks_like_content_check(code, message):
    """判断这个错误是不是内容审核类。"""

    joined = (str(code or "") + " " + str(message or "")).lower()

    for mark in CONTENT_CHECK_MARKS:
        if mark.lower() in joined:
            return True

    return False


# ==========================================
# 5. APIClient
# ==========================================

class APIClient:

    def __init__(self, api_key=None, base_url=None, model=None):

        self.api_key = api_key or os.getenv("TOKENPLAN_API_KEY")

        self.base_url = base_url or os.getenv("BASE_URL") or None

        self.model = model or os.getenv("MODEL") or "intern-s2"

        if not self.api_key:
            raise ValueError("未检测到 TOKENPLAN_API_KEY。请检查项目根目录中的 .env 文件。")

        client_kwargs = {
            "api_key": self.api_key,
            "timeout": REQUEST_TIMEOUT,
            "max_retries": MAX_RETRIES,
        }

        if self.base_url:
            client_kwargs["base_url"] = self.base_url

        self.client = OpenAI(**client_kwargs)

        print(
            f"APIClient 初始化成功，模型：{self.model}，"
            f"超时：{REQUEST_TIMEOUT:.0f} 秒，"
            f"自动重试：{MAX_RETRIES} 次"
        )

    # --------------------------------------
    # 5.1 图片
    # --------------------------------------

    @staticmethod
    def _get_mime_type(file_path):

        mime_type, _ = mimetypes.guess_type(str(file_path))

        if mime_type:
            return mime_type

        fallback = {
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".png": "image/png",
            ".webp": "image/webp",
            ".gif": "image/gif",
        }

        return fallback.get(Path(file_path).suffix.lower(), "application/octet-stream")

    @classmethod
    def _image_to_data_url(cls, file_path):
        """把本地图片读成 data URL。格式不支持就抛 ValueError。"""

        path = Path(file_path)

        if not path.exists():
            raise FileNotFoundError(f"图片不存在：{file_path}")

        if not path.is_file():
            raise ValueError(f"图片路径不是文件：{file_path}")

        mime_type = cls._get_mime_type(path)

        if mime_type not in {"image/jpeg", "image/png", "image/webp", "image/gif"}:
            raise ValueError(f"暂不支持的图片格式：{mime_type}")

        with open(path, "rb") as handle:
            encoded = base64.b64encode(handle.read()).decode("ascii")

        return f"data:{mime_type};base64,{encoded}"

    # --------------------------------------
    # 5.2 消息构造
    # --------------------------------------

    @staticmethod
    def _normalize_history(history):
        """只保留 user / assistant 且非空的条目。"""

        if not history:
            return []

        messages = []

        for item in history:

            if not isinstance(item, dict):
                continue

            role = item.get("role")
            content = item.get("content", "")

            if role not in ("user", "assistant"):
                continue

            if not isinstance(content, str):
                content = str(content)

            if not content.strip():
                continue

            messages.append({"role": role, "content": content})

        return messages

    def _build_user_content(self, user_message, image_paths=None):
        """无图片时返回字符串；有图片时返回 [{text}, {image_url}, ...]。"""

        user_message = (user_message or "").strip()

        if isinstance(image_paths, (str, Path)):
            image_paths = [str(image_paths)]
        else:
            image_paths = list(image_paths or [])

        if not image_paths:
            return user_message

        content = [
            {
                "type": "text",
                "text": user_message or "请分析我上传的图片。",
            }
        ]

        for file_path in image_paths:
            content.append({
                "type": "image_url",
                "image_url": {"url": self._image_to_data_url(file_path)},
            })

        return content

    def _build_messages(self, user_message, system_prompt=None, history=None, image_paths=None):

        messages = []

        if system_prompt and system_prompt.strip():
            messages.append({"role": "system", "content": system_prompt.strip()})

        messages.extend(self._normalize_history(history))

        messages.append({
            "role": "user",
            "content": self._build_user_content(user_message, image_paths),
        })

        return messages

    # --------------------------------------
    # 5.3 content 取值
    # --------------------------------------

    @staticmethod
    def _content_to_text(content):
        """把 str / dict / list / 任意对象统一转成文本。"""

        if content is None:
            return ""

        if isinstance(content, str):
            return content.strip()

        if isinstance(content, dict):

            for key in ("text", "content", "value"):
                value = content.get(key)
                if isinstance(value, str) and value.strip():
                    return value.strip()

            return ""

        if isinstance(content, (list, tuple)):

            parts = []

            for item in content:
                text = APIClient._content_to_text(item)
                if text:
                    parts.append(text)

            return "\n".join(parts).strip()

        text = getattr(content, "text", None)

        if isinstance(text, str) and text.strip():
            return text.strip()

        return str(content).strip()

    # --------------------------------------
    # 5.4 网关文本 / SSE 解析
    # --------------------------------------

    @staticmethod
    def _parse_text_payload(raw):
        """把 SSE(data: {...}) 或裸 JSON 文本解析成 dict；解析不出来返回 None。"""

        text = str(raw or "").strip()

        if not text:
            return None

        chunks = []

        if text.startswith("data:") or "\ndata:" in text:

            for line in text.splitlines():

                line = line.strip()

                if not line.startswith("data:"):
                    continue

                piece = line[len("data:"):].strip()

                if not piece or piece == "[DONE]":
                    continue

                chunks.append(piece)

        else:
            chunks.append(text)

        parsed = []

        for chunk in chunks:
            try:
                parsed.append(json.loads(chunk))
            except Exception:
                continue

        for item in parsed:
            if isinstance(item, dict) and item.get("choices"):
                return item

        for item in parsed:
            if isinstance(item, dict):
                return item

        return None

    @staticmethod
    def _json_text(value):
        """只有 dict 才序列化；SDK 对象不能 json.dumps。"""

        if not isinstance(value, dict):
            return ""

        try:
            return json.dumps(value, ensure_ascii=False)
        except Exception:
            return ""

    @staticmethod
    def _raise_for_error_payload(payload, raw_text=""):
        """payload 里带 error 字段时，按审核类 / 其它错误抛对应异常。"""

        error = _safe_get(payload, "error", None)

        code = ""
        message = ""

        if isinstance(error, dict):
            code = str(error.get("code") or error.get("type") or "")
            message = str(error.get("message") or "")
        elif error:
            message = str(error)

        detail_source = raw_text or APIClient._json_text(payload) or APIClient._dump_response(payload)

        if _looks_like_content_check(code, message):

            raise ModelContentRejected(
                "上游内容审核拦截了本次请求（" + (code or "content_check") + "）："
                + (message or "未提供原因"),
                code=code or "content_check",
                detail=_dump_text(detail_source),
            )

        raise ModelResponseError(
            "网关返回了错误，而不是模型回答。\n"
            "错误码：" + (code or "未知") + "\n"
            "错误信息：" + (message or "未提供") + "\n"
            "原始内容诊断：\n" + _dump_text(detail_source)
        )

    # --------------------------------------
    # 5.5 结构诊断
    # --------------------------------------

    @staticmethod
    def _dump_response(response, limit=1500):
        """把响应对象的结构说清楚，用于报错信息。"""

        lines = ["响应类型：" + type(response).__name__]

        choices = _safe_get(response, "choices", None)

        if isinstance(choices, (list, tuple)):
            lines.append("choices 数量：" + str(len(choices)))
        else:
            lines.append("choices 字段类型：" + type(choices).__name__)

        if isinstance(choices, (list, tuple)) and choices:

            first = choices[0]

            lines.append("finish_reason：" + repr(_safe_get(first, "finish_reason", None)))

            message = _safe_get(first, "message", None)

            lines.append("message 类型：" + type(message).__name__)

            content = _safe_get(message, "content", None)

            lines.append("content 类型：" + type(content).__name__)

            if isinstance(content, str):
                lines.append("content 长度：" + str(len(content)))

        error_field = _safe_get(response, "error", None)

        if error_field:
            lines.append("error 字段：" + str(error_field)[:400])

        raw = None

        for method_name in ("model_dump_json", "to_json"):

            method = _safe_get(response, method_name, None)

            if callable(method):
                try:
                    raw = method()
                    break
                except Exception:
                    raw = None

        if raw is None:
            try:
                raw = str(response)
            except Exception:
                raw = "（无法转成字符串）"

        if isinstance(raw, bytes):
            raw = raw.decode("utf-8", "replace")

        lines.append("原始内容：" + _dump_text(str(raw), limit))

        return "\n".join("  " + line for line in lines)

    # --------------------------------------
    # 5.6 提取回答
    # --------------------------------------

    @classmethod
    def _extract_answer(cls, response):
        """从响应里取正文；任何异常情况都抛带诊断的 ModelResponseError。"""

        if response is None:
            raise ModelResponseError("模型没有返回任何响应对象（response 为 None）。")

        raw_text = ""

        if isinstance(response, (bytes, bytearray)):

            raw_text = bytes(response).decode("utf-8", "replace")

            parsed = cls._parse_text_payload(raw_text)

            if parsed is None:
                raise ModelResponseError(
                    "网关返回的是二进制/文本，但不是可解析的 JSON 或 SSE。\n"
                    "原始内容诊断：\n" + _dump_text(raw_text)
                )

            response = parsed

        elif isinstance(response, str):

            raw_text = response

            parsed = cls._parse_text_payload(raw_text)

            if parsed is None:
                raise ModelResponseError(
                    "网关返回的是一段文本，既不是标准 JSON，也不是合法的 SSE 数据。\n"
                    "原始内容诊断：\n" + _dump_text(raw_text)
                )

            response = parsed

        choices = _safe_get(response, "choices", None)

        if not choices:

            cls._raise_for_error_payload(response, raw_text)

            raise ModelResponseError(
                "模型返回里没有 choices 字段，或 choices 是空的。\n"
                "原始响应诊断：\n" + cls._dump_response(response)
            )

        try:
            first = choices[0]
        except (TypeError, IndexError, KeyError) as error:
            raise ModelResponseError(
                "无法取出 choices[0]。\n原始响应诊断：\n" + cls._dump_response(response)
            ) from error

        message = _safe_get(first, "message", None)

        if message is None:
            raise ModelResponseError(
                "choices[0] 里没有 message 字段。\n原始响应诊断：\n" + cls._dump_response(response)
            )

        finish_reason = _safe_get(first, "finish_reason", None)

        text = cls._content_to_text(_safe_get(message, "content", None))

        if not text:

            reasoning = (
                _safe_get(message, "reasoning_content", None)
                or _safe_get(message, "reasoning", None)
            )

            if reasoning:
                text = cls._content_to_text(reasoning)
                print("[api_client] 提示：content 为空，已回退使用 reasoning_content。")

        if not text:
            raise ModelResponseError(
                "模型返回了空内容，finish_reason=" + repr(finish_reason)
                + "\n原始响应诊断：\n" + cls._dump_response(response)
            )

        if finish_reason == "length":
            print("[api_client] 提示：本次回答被 max_tokens 截断（finish_reason=length）。")

        return text.strip()

    # --------------------------------------
    # 5.7 调用
    # --------------------------------------

    def chat(self, user_message, system_prompt=None, history=None, image_paths=None):
        """调用模型并返回纯文本回答。失败时抛 ModelContentRejected / ModelResponseError / RuntimeError。"""

        messages = self._build_messages(
            user_message=user_message,
            system_prompt=system_prompt,
            history=history,
            image_paths=image_paths,
        )

        try:
            response = self.client.chat.completions.create(model=self.model, messages=messages)

        except ModelContentRejected:
            raise

        except Exception as error:

            text = str(error)

            if _looks_like_content_check("", text):
                raise ModelContentRejected(
                    "上游内容审核拦截了本次请求：" + _dump_text(text, 400),
                    code="content_check_rejected",
                    detail=_dump_text(text),
                ) from error

            raise RuntimeError(
                "模型调用失败：" + type(error).__name__ + "：" + text
            ) from error

        answer = self._extract_answer(response)

        if not answer:
            raise ModelResponseError("模型返回了空回答。")

        return answer
