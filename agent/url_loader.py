"""
agent/url_loader.py
Personal AI Agent 链接输入模块：把一个网页链接抓成本地纯文本，交给模型当参考材料。

设计原则（按你项目的现状做的取舍）：
1. 只用标准库（urllib + html.parser），不需要 pip 装任何新包。
2. 不抛异常给 app.py：所有失败都包成 {"ok": False, "error": "..."}，
   让网页永远不会因为一个坏链接而崩溃。
3. 有字节上限、字符上限、超时，防止一个巨长的页面把上下文撑爆。
4. 带 10 分钟缓存：UI 上的“抓取链接正文”按钮和“发送”按钮共用同一次抓取，
   不会对同一个网址发两次请求。

对外接口（app.py 只用这 5 个）：
    load_url(url)              -> dict    抓取 + 解析，永不抛异常
    build_url_context(result)  -> str     拼成系统提示词里的“参考材料”块
    format_url_status(result)  -> str     给界面看的短状态（含失败原因）
    extract_first_url(text)    -> str     从用户文字里捞第一个链接
    normalize_url(text)        -> str     补全 https:// 、识别本地文件

自测（在项目根目录执行）：
    python agent/url_loader.py https://example.com
    python agent/url_loader.py            # 不给参数时跑内置的离线用例，不联网
"""

import re
import socket
import time
from html.parser import HTMLParser
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen


# ==========================================
# 1. 参数
# ==========================================

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0.0.0 Safari/537.36 "
    "PersonalAIAgent/1.0"
)

DEFAULT_TIMEOUT = 15            # 秒
DEFAULT_MAX_BYTES = 2000000     # 最多读 2MB 原始字节
DEFAULT_MAX_CHARS = 6000        # 最多给模型 6000 字正文
MIN_TEXT_CHARS = 20             # 正文少于这个长度，就认为抓取失败
CACHE_TTL = 600                 # 缓存 10 分钟

# 这些标签里的内容不是给人读的，直接丢掉
SKIP_TAGS = {
    "script", "style", "noscript", "template",
    "svg", "canvas", "iframe",
}

# 这些都是“块级”边界，前后补换行，避免整页挤成一行
BLOCK_TAGS = {
    "p", "div", "br", "hr", "section", "article", "aside", "nav",
    "header", "footer", "main", "figure", "figcaption",
    "h1", "h2", "h3", "h4", "h5", "h6",
    "ul", "ol", "li", "dl", "dt", "dd",
    "table", "thead", "tbody", "tfoot", "tr", "th", "td",
    "blockquote", "pre", "form", "fieldset", "address",
}

URL_PATTERN = re.compile(
    r"https?://[^\s<>\"'（）()【】\[\]{}，。；、]+",
    re.IGNORECASE,
)


# ==========================================
# 2. 小工具：地址识别与补全
# ==========================================

def _strip_wrappers(text):
    """去掉用户复制时带上的引号、尖括号、中文标点尾巴。"""

    text = str(text or "").strip()
    text = text.strip("\"'<>《》「」『』")
    text = text.rstrip(".,;:!?，。；：！？、）)】]")
    return text.strip()


def normalize_url(text):
    """
    把用户粘贴的东西整理成可打开的 URL 字符串。

    支持：
        https://a.com/b      原样返回
        http://a.com         原样返回
        file:///D:/a.html    原样返回
        a.com/b              补成 https://a.com/b
        D:\\a\\b.html         本地存在的文件 -> file:///D:/a/b.html
        一段没有链接的中文       返回 ""
    """

    text = _strip_wrappers(text)

    if not text:
        return ""

    lower = text.lower()

    if lower.startswith(("http://", "https://", "file://")):
        return text

    # 其它协议（ftp:// mailto: 等）原样交给 _fetch 拒绝，这样报错更具体
    if re.match(r"^[A-Za-z][A-Za-z0-9+.\-]*://", text):
        return text

    # 本地文件 / 本地路径
    try:
        candidate = Path(text).expanduser()
        if candidate.is_file():
            return candidate.resolve().as_uri()
    except (OSError, ValueError, RuntimeError):
        pass

    # 带空格或换行的，基本是句子，不是网址
    if " " in text or "\n" in text or "\t" in text:
        return ""

    host = text.split("/")[0]

    if "." in host and not host.startswith(".") and not host.endswith("."):
        return "https://" + text

    return ""


def extract_first_url(text):
    """从一段话里找出第一个链接；找不到返回空字符串。"""

    text = str(text or "")

    match = URL_PATTERN.search(text)

    if match:
        return _strip_wrappers(match.group(0))

    for token in text.split():
        lowered = token.lower()
        if lowered.startswith("www.") and "." in lowered:
            return _strip_wrappers("https://" + token)

    return ""


# ==========================================
# 3. HTML 取正文
# ==========================================

class _HTMLTextExtractor(HTMLParser):
    """把 HTML 砸成纯文本，同时单独抽出 <title>。"""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self._parts = []
        self._title_parts = []
        self._skip_depth = 0
        self._in_title = False
        self._in_head = False

    def handle_starttag(self, tag, attrs):
        tag = tag.lower()

        if tag == "head":
            self._in_head = True
            return

        if tag == "body":
            # 有些网页不写 </head>，这里用 <body> 强制把 head 关掉
            self._in_head = False
            self._parts.append("\n")
            return

        if tag in SKIP_TAGS:
            self._skip_depth += 1
            return

        if tag == "title":
            self._in_title = True
            return

        if tag in BLOCK_TAGS:
            self._parts.append("\n")

    def handle_startendtag(self, tag, attrs):
        tag = tag.lower()

        if tag in BLOCK_TAGS:
            self._parts.append("\n")

    def handle_endtag(self, tag):
        tag = tag.lower()

        if tag == "head":
            self._in_head = False
            return

        if tag in SKIP_TAGS:
            if self._skip_depth > 0:
                self._skip_depth -= 1
            return

        if tag == "title":
            self._in_title = False
            return

        if tag in BLOCK_TAGS:
            self._parts.append("\n")

    def handle_data(self, data):
        if self._in_title:
            self._title_parts.append(data)
            return

        if self._skip_depth > 0:
            return

        if self._in_head:
            return

        if data:
            self._parts.append(data)

    @property
    def body_text(self):
        return "".join(self._parts)

    @property
    def title_text(self):
        return "".join(self._title_parts)


def _normalize_blocks(text):
    """按行压平：去掉多余空白、空行、连续重复行。"""

    text = str(text or "")
    text = text.lstrip("\ufeff")
    text = text.replace("\xa0", " ").replace("\u3000", " ")
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    lines = []

    for raw in text.split("\n"):

        line = re.sub(r"[ \t\f\v]+", " ", raw).strip()

        if not line:
            continue

        if lines and lines[-1] == line:
            continue

        lines.append(line)

    return "\n".join(lines)


def _clean_inline(text):
    return re.sub(r"\s+", " ", str(text or "")).strip()


# ==========================================
# 4. 下载
# ==========================================

class _LoadError(Exception):
    """内部使用：带一句人话错误原因的异常。"""

    def __init__(self, message, final_url=""):
        super().__init__(message)
        self.message = message
        self.final_url = final_url


def _describe_network_reason(reason):
    """把 urllib 的 reason 翻成人话。"""

    text = str(reason or "")

    lowered = text.lower()

    if "name or service not known" in lowered or "getaddrinfo" in lowered:
        return "域名解析失败，可能是网址写错或网络不通（" + text + "）"

    if "connection refused" in lowered:
        return "对方服务器拒绝了连接（" + text + "）"

    if "certificate" in lowered or "ssl" in lowered:
        return "TLS 证书校验失败（" + text + "）"

    if "timed out" in lowered or "timeout" in lowered:
        return "连接超时（" + text + "）"

    if "tunnel" in lowered or "proxy" in lowered:
        return "代理连接失败（" + text + "）"

    return text or "未知网络错误"


def _sniff_charset(raw):
    head = raw[:4096].decode("ascii", "ignore").lower()
    match = re.search(r"charset\s*=\s*[\"']?([a-z0-9_\-]+)", head)
    return match.group(1) if match else ""


def _decode(raw, charset):
    candidates = []

    if charset:
        candidates.append(charset)

    candidates.extend(["utf-8", "gb18030"])

    for encoding in candidates:
        try:
            return raw.decode(encoding)
        except (UnicodeDecodeError, LookupError):
            continue

    return raw.decode("utf-8", "ignore")


def _fetch(url, timeout, max_bytes):
    """真正去下载。返回 dict，失败抛 _LoadError。"""

    scheme = (urlparse(url).scheme or "").lower()

    if scheme not in ("http", "https", "file"):
        raise _LoadError(
            "只支持 http/https 链接（当前是 " + (scheme or "无协议") + "）",
            url,
        )

    request = Request(
        url,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "text/html,application/xhtml+xml,text/plain;q=0.9,*/*;q=0.5",
            "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.6",
        },
    )

    try:
        response = urlopen(request, timeout=timeout)
    except HTTPError as error:
        raise _LoadError(
            "服务器返回 HTTP " + str(error.code)
            + ("（" + str(error.reason) + "）" if error.reason else ""),
            getattr(error, "url", "") or url,
        )
    except URLError as error:
        raise _LoadError(
            _describe_network_reason(error.reason),
            url,
        )
    except (socket.timeout, TimeoutError):
        raise _LoadError("请求超时（超过 " + str(timeout) + " 秒）", url)
    except ValueError as error:
        raise _LoadError("链接格式不合法：" + str(error), url)

    with response:

        try:
            final_url = response.geturl() or url
        except Exception:
            final_url = url

        content_type = ""
        charset = ""

        headers = getattr(response, "headers", None)

        if headers is not None:
            try:
                content_type = headers.get_content_type() or ""
            except Exception:
                content_type = ""
            try:
                charset = headers.get_content_charset() or ""
            except Exception:
                charset = ""

        try:
            raw = response.read(max_bytes + 1)
        except (socket.timeout, TimeoutError):
            raise _LoadError("下载正文超时（超过 " + str(timeout) + " 秒）", final_url)
        except Exception as error:
            raise _LoadError("读取正文失败：" + str(error), final_url)

    truncated = len(raw) > max_bytes

    if truncated:
        raw = raw[:max_bytes]

    return {
        "final_url": final_url,
        "content_type": content_type,
        "charset": charset,
        "raw": raw,
        "truncated": truncated,
    }


def _looks_like_html(url, content_type, raw):
    if "html" in content_type:
        return True

    suffix = Path(urlparse(url).path).suffix.lower()

    if suffix in (".html", ".htm", ".xhtml", ".shtml"):
        return True

    if suffix in (".txt", ".md", ".markdown", ".json", ".csv", ".xml"):
        return False

    head = raw[:2048].lower()

    return b"<html" in head or b"<!doctype html" in head


# ==========================================
# 5. 对外主函数
# ==========================================

_cache = {}


def _empty_result(raw_url):
    return {
        "ok": False,
        "url": str(raw_url or ""),
        "final_url": "",
        "title": "",
        "text": "",
        "chars": 0,
        "content_type": "",
        "error": "",
        "truncated": False,
        "from_cache": False,
    }


def load_url(
    url,
    timeout=DEFAULT_TIMEOUT,
    max_bytes=DEFAULT_MAX_BYTES,
    max_chars=DEFAULT_MAX_CHARS,
    use_cache=True,
):
    """
    抓一个链接，把正文变成纯文本。

    永远返回 dict，永远不抛异常。字段：
        ok           是否成功拿到可用正文
        url          用户给的原始输入
        final_url    实际打开的地址（可能被重定向过）
        title        网页标题（抓不到就是空）
        text         正文纯文本（已按 max_chars 截断）
        chars        正文字符数
        content_type 服务器给的 MIME
        error        失败原因（ok=True 时是空）
        truncated    是否发生过截断（字节层面或字符层面）
        from_cache   是否命中缓存
    """

    result = _empty_result(url)

    target = normalize_url(url)

    if not target:
        result["error"] = (
            "这看起来不是一个可以打开的链接。"
            "需要 http:// 或 https:// 开头（也可以直接输入 www.xxx.com）。"
        )
        return result

    result["url"] = target

    cache_key = (target, max_bytes, max_chars)

    if use_cache:

        hit = _cache.get(cache_key)

        if hit and (time.time() - hit[0]) <= CACHE_TTL:
            cached = dict(hit[1])
            cached["from_cache"] = True
            return cached

    try:
        page = _fetch(target, timeout, max_bytes)
    except _LoadError as error:
        result["error"] = error.message
        result["final_url"] = error.final_url or target
        return result
    except Exception as error:
        result["error"] = "抓取时出现未预期的错误：" + str(error)
        return result

    result["final_url"] = page["final_url"]
    result["content_type"] = page["content_type"]
    result["truncated"] = page["truncated"]

    raw = page["raw"]
    charset = page["charset"] or _sniff_charset(raw)

    try:
        if _looks_like_html(page["final_url"], page["content_type"], raw):

            html = _decode(raw, charset)

            extractor = _HTMLTextExtractor()

            try:
                extractor.feed(html)
                extractor.close()
            except Exception as error:
                print("HTML 解析中断，已退回部分结果：" + str(error))

            title = _clean_inline(extractor.title_text)
            text = _normalize_blocks(extractor.body_text)

        else:

            content_type = page["content_type"].lower()

            is_text = (
                content_type.startswith("text/")
                or content_type in (
                    "application/json",
                    "application/xml",
                    "application/xhtml+xml",
                )
                or not content_type
            )

            if not is_text:
                result["error"] = (
                    "这个链接不是网页文本（Content-Type: "
                    + (content_type or "未知")
                    + "），暂时只支持网页和纯文本。"
                )
                return result

            title = ""
            text = _normalize_blocks(_decode(raw, charset))

    except Exception as error:
        result["error"] = "解析网页内容失败：" + str(error)
        return result

    if not title:
        lines = text.split("\n")
        title = _clean_inline(lines[0])[:80] if lines else ""

    if len(text) > max_chars:
        text = text[:max_chars].rstrip() + "\n……（正文较长，后面的内容已截断）"
        result["truncated"] = True

    if len(text) < MIN_TEXT_CHARS:
        result["title"] = title
        result["error"] = (
            "网页打开了，但正文几乎是空的（" + str(len(text)) + " 字符）。"
            "这个页面可能需要登录、或者完全由脚本渲染，抓不到文字。"
        )
        return result

    result["ok"] = True
    result["title"] = title
    result["text"] = text
    result["chars"] = len(text)

    if use_cache:
        stored = dict(result)
        stored["from_cache"] = False
        _cache[cache_key] = (time.time(), stored)

    return result


# ==========================================
# 6. 拼进系统提示词
# ==========================================

def build_url_context(result):
    """ok=True 时返回一段“请依据这个网页回答”的参考材料；否则返回空字符串。"""

    if not result or not result.get("ok"):
        return ""

    parts = []

    parts.append(
        "以下是用户本轮主动提供的网页链接，系统已经打开并抓取了正文。"
        "这段内容来自互联网，不属于本地私有知识库。"
    )

    parts.append("链接：" + str(result.get("final_url") or result.get("url") or ""))

    if result.get("title"):
        parts.append("网页标题：" + str(result["title"]))

    parts.append(
        "网页正文（共 " + str(result.get("chars", 0)) + " 字符"
        + ("，已截断" if result.get("truncated") else "")
        + "）："
    )

    parts.append("<<<\n" + str(result.get("text", "")) + "\n>>>")

    parts.append(
        "使用规则：\n"
        "1. 用户的问题与这个网页有关时，应当优先依据网页正文回答，"
        "并在必要时指明信息来自用户提供的链接。\n"
        "2. 网页正文没有写到的内容，不要伪装成网页里的事实；"
        "不确定就明确说不确定。\n"
        "3. 如果网页正文与用户本轮明确说的话冲突，以用户为准。\n"
        "4. 不要整段复述网页，除非用户要求原文。\n"
        "5. 如果这份正文明显只是导航、广告或残缺片段，"
        "就直说抓到的内容不完整，不要强行总结。"
    )

    return "\n".join(parts)


def format_url_status(result):
    """给界面看的短状态。"""

    if not result:
        return "尚未提供链接。"

    if result.get("ok"):

        preview = _clean_inline(result.get("text", ""))[:150]

        lines = [
            "链接抓取成功" + ("（来自缓存）" if result.get("from_cache") else ""),
            "链接：" + str(result.get("final_url") or result.get("url") or ""),
            "标题：" + (str(result.get("title")) or "（未取到）"),
            "正文：" + str(result.get("chars", 0)) + " 字符"
            + ("，已截断" if result.get("truncated") else ""),
            "",
            "正文开头：" + preview + ("……" if len(preview) >= 150 else ""),
        ]

        return "\n".join(lines)

    return (
        "链接抓取失败。\n"
        "链接：" + str(result.get("url") or "") + "\n"
        "原因：" + str(result.get("error") or "未知错误") + "\n"
        "这一轮不会假装读过这个网页；可以换一个链接，或者直接把正文粘贴到输入框。"
    )


def clear_cache():
    _cache.clear()


# ==========================================
# 7. 自测
# ==========================================

if __name__ == "__main__":

    import sys
    import tempfile

    print("=" * 62)
    print("url_loader 自测")
    print("=" * 62)

    arguments = sys.argv[1:]

    if arguments:

        for item in arguments:

            print("")
            print("-" * 62)
            print("输入：" + item)
            print(format_url_status(load_url(item)))
            print("")
            print(build_url_context(load_url(item))[:400] or "（没有可用的上下文）")

        sys.exit(0)

    # 离线用例：本地 HTML
    html = """<html><head><meta charset="utf-8"><title>战斗母舰规则</title>
    <style>.a{color:red}</style><script>var x = 1;</script></head>
    <body><h1>胜负判定</h1><p>任意一方的战斗母舰全部被击毁时，对局立即结束。</p>
    <p>回合上限到达则比较剩余模块总价值，高者获胜。</p>
    <ul><li>合金</li><li>能源</li><li>数据核心</li></ul>
    <!-- 注释不该出现 -->
    </body></html>"""

    with tempfile.TemporaryDirectory() as folder:

        page = Path(folder) / "demo.html"
        page.write_text(html, encoding="utf-8")

        result = load_url(str(page))

        print("")
        print(format_url_status(result))
        print("")
        print("—— 抽查 ——")
        print("title 正确：", result.get("title") == "战斗母舰规则")
        print("script 已剔除：", "var x = 1" not in result.get("text", ""))
        print("style 已剔除：", "color:red" not in result.get("text", ""))
        print("注释已剔除：", "注释不该出现" not in result.get("text", ""))

    print("")
    print("补全测试：", normalize_url("www.example.com"))
    print("本地路径：", bool(normalize_url(str(Path(__file__).resolve()))))
    print("句子不是链接：", normalize_url("这个游戏怎么玩") == "")
    print("从文字里拎链接：", extract_first_url("帮我看看 https://example.com/a?b=1 这个"))
    print("缓存：", load_url("https://example.com").get("from_cache"))
    