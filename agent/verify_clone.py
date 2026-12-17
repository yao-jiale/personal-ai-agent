"""
verify_clone.py
Personal AI Agent —— 克隆后自检（离线，不联网，不调用模型，不花钱）

什么时候用：
    把项目 push 到 GitHub、在另一台机器 git clone 下来之后，先跑这个脚本，
    确认「文件齐、依赖齐、代码能编译、配置有值、知识库能找到」，
    再执行 python app.py。

用法：
    python verify_clone.py            # 基础检查（推荐先跑这个）
    python verify_clone.py --deep     # 额外真正 import app，构建一次 Gradio 界面

退出码：
    0 = 没有 FAIL，可以 python app.py
    1 = 有 FAIL，按提示逐条修

说明：
    - 只用标准库，不需要先装依赖也能运行；
    - 不打印密钥明文，只打印首 6 位 + 长度；
    - 只读，不改动任何项目文件。
"""

import importlib.util
import subprocess
import sys
from pathlib import Path


_HERE = Path(__file__).resolve().parent

# 本脚本放在 agent/ 下时，项目根目录是上一级；放在根目录时就是当前目录。
if (_HERE / "agent").is_dir():

    ROOT = _HERE

else:

    ROOT = _HERE.parent

# 模块名 -> pip 包名
REQUIRED_MODULES = [
    ("dotenv", "python-dotenv"),
    ("openai", "openai"),
    ("gradio", "gradio"),
    ("sklearn", "scikit-learn"),
    ("numpy", "numpy"),
    ("PIL", "pillow"),
]

# 运行时必须具备的文件
REQUIRED_FILES = [
    "app.py",
    "requirements.txt",
    ".env.example",
    "agent/__init__.py",
    "agent/api_client.py",
    "agent/memory.py",
    "agent/knowledge_base.py",
    "agent/vector_db.py",
    "agent/prompts.py",
    "agent/input_parser.py",
    "agent/task_router.py",
    "agent/image_handler.py",
    "agent/url_loader.py",
]

REQUIRED_ENV_KEYS = [
    "TOKENPLAN_API_KEY",
    "BASE_URL",
    "MODEL",
]

KB_SUFFIXES = (".txt", ".md", ".markdown", ".json")

BACKGROUND_NAMES = ("bg.jpg", "bg.jpeg", "bg.png", "bg.webp")

_results = []


def add(level, message):
    """level: OK / WARN / FAIL"""
    _results.append((level, message))
    print("[" + level + "] " + message)


def note(message):
    print("       " + message)


# ==========================================
# 1. Python 版本
# ==========================================

def check_python():

    version = ".".join(str(item) for item in sys.version_info[:3])

    # gradio 6.31.0 在 PyPI 上 requires_python >=3.10，3.9 装不上
    if sys.version_info >= (3, 10):
        add("OK", "Python 版本：" + version)
    else:
        add("FAIL", "Python 版本过低：" + version + "，gradio 6.31.0 要求 3.10 及以上")

    add("OK", "解释器：" + sys.executable)


# ==========================================
# 2. 文件是否齐全
# ==========================================

def check_files():

    missing = []

    for relative in REQUIRED_FILES:

        path = ROOT / relative

        if not path.is_file():
            missing.append(relative)

    if missing:
        add("FAIL", "缺少必需文件：" + "、".join(missing))
        note("请在项目根目录执行本脚本；若确实缺文件，说明 clone 不完整或漏提交")
    else:
        add("OK", "必需文件齐全（" + str(len(REQUIRED_FILES)) + " 个）")


# ==========================================
# 3. 依赖
# ==========================================

def check_modules():

    missing = []

    for module_name, package_name in REQUIRED_MODULES:

        try:
            found = importlib.util.find_spec(module_name) is not None
        except Exception:
            found = False

        if found:
            # 顺带打印已装版本，方便和 requirements.txt 对照
            try:
                from importlib.metadata import version as _version
                _ver = _version(package_name)
            except Exception:
                _ver = "?"
            add("OK", "依赖可用：" + package_name + " " + _ver)
        else:
            missing.append(package_name)
            add("FAIL", "缺少依赖：" + package_name)

    if missing:
        note("安装：python -m pip install -r requirements.txt")
        note("pip 不可用时先试：python -m ensurepip --upgrade")


# ==========================================
# 4. 全部 .py 编译
# ==========================================

def collect_py_files():

    targets = []

    for name in ("app.py", "verify_clone.py", "check_env.py"):
        path = ROOT / name
        if path.is_file():
            targets.append(path)

    for folder in ("agent", "tools"):
        directory = ROOT / folder
        if directory.is_dir():
            targets.extend(sorted(directory.glob("*.py")))

    return targets


def check_compile():

    targets = collect_py_files()

    if not targets:
        add("FAIL", "没有找到任何 .py 文件，确认是不是在项目根目录执行")
        return

    failed = 0

    for path in targets:

        try:
            source = path.read_text(encoding="utf-8-sig")
            compile(source, str(path), "exec")
        except SyntaxError as error:
            failed += 1
            add(
                "FAIL",
                "语法错误 " + path.relative_to(ROOT).as_posix()
                + " 第 " + str(error.lineno) + " 行：" + str(error.msg),
            )
        except Exception as error:
            failed += 1
            add("FAIL", "无法读取 " + path.relative_to(ROOT).as_posix() + "：" + str(error))

    if failed == 0:
        add("OK", "全部 " + str(len(targets)) + " 个 .py 编译通过")


# ==========================================
# 5. .env 配置
# ==========================================

def read_env_file(path):

    data = {}

    text = path.read_text(encoding="utf-8-sig")

    for line in text.splitlines():

        line = line.strip()

        if not line or line.startswith("#") or "=" not in line:
            continue

        key, value = line.split("=", 1)

        value = value.strip()

        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]

        data[key.strip()] = value

    return data


def mask(value):

    if len(value) <= 8:
        return "***（长度 " + str(len(value)) + "）"

    return value[:6] + "***（长度 " + str(len(value)) + "）"


def check_env():

    env_path = ROOT / ".env"

    if not env_path.is_file():
        add("FAIL", "缺少 .env")
        note("复制模板：copy .env.example .env   （macOS/Linux: cp .env.example .env）")
        note("然后填入 TOKENPLAN_API_KEY / BASE_URL / MODEL 三个字段")
        return

    add("OK", "找到 .env")

    try:
        env_data = read_env_file(env_path)
    except Exception as error:
        add("FAIL", "无法读取 .env：" + str(error))
        return

    for key in REQUIRED_ENV_KEYS:

        value = env_data.get(key, "").strip()

        if not value:
            add("FAIL", ".env 中 " + key + " 为空")
            continue

        if "your_api_key_here" in value or "你的真实" in value:
            add("FAIL", ".env 中 " + key + " 还是模板占位值，需要填真实值")
            continue

        if key == "TOKENPLAN_API_KEY":
            add("OK", key + " 已填写：" + mask(value))
        elif key == "BASE_URL":
            if value.startswith("http"):
                add("OK", key + " = " + value)
            else:
                add("WARN", key + " 不像是 http(s) 地址：" + value)
        else:
            add("OK", key + " = " + value)


# ==========================================
# 6. 背景图
# ==========================================

def check_background():

    for name in BACKGROUND_NAMES:

        path = ROOT / "assets" / name

        if path.is_file():
            add("OK", "背景图：" + path.relative_to(ROOT).as_posix())
            return

    add("WARN", "没有 assets/bg.jpg（或 png/webp）")
    note("界面会用内置渐变代替，功能不受影响；想要自己的背景就把图放进 assets/ 并改名 bg.jpg")


# ==========================================
# 7. 私有知识库
# ==========================================

def check_knowledge():

    directory = ROOT / "data" / "knowledge"

    if not directory.is_dir():
        add("FAIL", "缺少目录 data/knowledge/")
        note("把知识库文本放进去（.txt / .md / .json），否则启动时 PrivateKnowledgeBase 会报错")
        return

    candidates = []

    for item in sorted(directory.iterdir()):

        if not item.is_file():
            continue

        if item.suffix.lower() not in KB_SUFFIXES:
            continue

        try:
            if item.stat().st_size > 0:
                candidates.append(item)
        except OSError:
            continue

    if not candidates:
        add("FAIL", "data/knowledge/ 里没有可用的知识库文件")
        note("支持 .txt / .md / .json，且不能是空文件")
        return

    preferred = directory / "encyclopedia.txt"

    if preferred.is_file():
        add("OK", "知识库将加载：data/knowledge/encyclopedia.txt")
    else:
        add("FAIL", "没找到 data/knowledge/encyclopedia.txt（当前版本固定读这个文件名）")
        note("把知识库文件改名为 encyclopedia.txt，或按 README 第 5 节改 app.py 一行")


def check_vector_db():

    module_path = ROOT / "agent" / "vector_db.py"

    if not module_path.is_file():
        add("FAIL", "缺少向量数据库模块 agent/vector_db.py")
        return

    add("OK", "向量数据库模块存在：agent/vector_db.py")

    db_file = ROOT / "data" / "vector_db" / "vectors.json"

    if db_file.is_file():
        add("OK", "本地向量数据库文件已存在：data/vector_db/vectors.json")
    else:
        add("WARN", "还没有 data/vector_db/vectors.json")
        note("首次启动 app.py 时会自动从知识库建库；也可以先跑：python agent/vector_db.py --rebuild")


# ==========================================
# 8. 运行期目录
# ==========================================

def check_runtime_dirs():

    sessions = ROOT / "data" / "sessions"
    uploads = ROOT / "data" / "uploads"

    if sessions.is_dir():
        add("OK", "data/sessions/ 已存在")
    else:
        add("WARN", "data/sessions/ 还不存在（首次运行会自动创建，可忽略）")

    if uploads.is_dir():
        add("OK", "data/uploads/ 已存在")
    else:
        add("WARN", "data/uploads/ 还不存在（首次上传图片会自动创建，可忽略）")


# ==========================================
# 9. 深度检查：真正 import app
# ==========================================

def check_deep():

    print("-" * 62)
    print("[..] --deep：真正导入 app.py（会构建一次 Gradio 界面，不启动服务）")

    code = "import app; print('__UI_OK__')"

    try:
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=180,
        )
    except subprocess.TimeoutExpired:
        add("FAIL", "导入 app.py 超时（180 秒）")
        return
    except Exception as error:
        add("FAIL", "无法启动子进程：" + str(error))
        return

    output = (proc.stdout or b"").decode("utf-8", "replace")

    if proc.returncode == 0 and "__UI_OK__" in output:
        add("OK", "app.py 可导入，界面构建成功")
        return

    add("FAIL", "app.py 导入失败（返回码 " + str(proc.returncode) + "）")

    for line in output.strip().splitlines()[-12:]:
        note(line)


# ==========================================
# 主流程
# ==========================================

def main(argv):

    deep = "--deep" in argv

    print("=" * 62)
    print("Personal AI Agent 克隆自检")
    print("项目目录：" + str(ROOT))
    print("=" * 62)

    check_python()
    check_files()
    check_modules()
    check_compile()
    check_env()
    check_background()
    check_knowledge()
    check_vector_db()
    check_runtime_dirs()

    if deep:
        check_deep()

    fails = [item for item in _results if item[0] == "FAIL"]
    warns = [item for item in _results if item[0] == "WARN"]
    oks = len(_results) - len(fails) - len(warns)

    print("-" * 62)
    print(
        "结果：OK " + str(oks) + " 项，WARN " + str(len(warns))
        + " 项，FAIL " + str(len(fails)) + " 项"
    )
    print("判据：只看 FAIL 数，FAIL = 0 就可以 python app.py。")
    print(
        "注：OK / WARN 的项数随环境变化——"
        "data/sessions/、data/uploads/ 已存在时记 OK 而不是 WARN；"
        "目录里多了 check_env.py 时“编译通过”的文件数也会跟着变。"
    )

    if fails:
        print("说明：退出码 1 只代表存在 FAIL 项，不是崩溃（不会有报错堆栈）")
        print("下一步：按上面 FAIL 逐条修，再重新执行 python verify_clone.py")
        return 1

    if deep:
        print("下一步：python app.py")
    else:
        print("下一步：python verify_clone.py --deep   （可选，验证界面能构建）")
        print("     然后：python app.py")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))