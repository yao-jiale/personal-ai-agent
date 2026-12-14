"""
check_env.py
Personal AI Agent - 本地环境自检（无 pip 版 v2）

放在项目根目录（与 app.py 同级），然后执行：
    python check_env.py

特点：
1. 只用标准库，不需要 pip，也不会去安装任何东西
2. 不联网、不调用模型、不花你的额度
3. 不打印 API 密钥明文
4. 只读检查，不改动任何项目文件

检查项：
1. Python 解释器信息（版本 / 路径 / 是否虚拟环境）
2. pip 能不能用；不能用时打印 4 条替代方案
3. 6 个运行依赖能不能导入（会额外尝试项目里的 libs/ 等本地目录）
4. 机器上其它 Python 是不是已经装好依赖（找到就直接用那个跑）
5. .env 配置（密钥打码）
6. 私有知识库文本
7. 所有 .py 编译 + “return 了未定义变量” 静态检查

退出码：
0 = 依赖齐全，.env 与知识库就绪
1 = 有 FAIL，按提示逐条修
"""

import ast
import builtins
import importlib
import os
import re
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
AGENT_DIR = PROJECT_ROOT / "agent"
TOOLS_DIR = PROJECT_ROOT / "tools"
KNOWLEDGE_FILE = PROJECT_ROOT / "data" / "knowledge" / "encyclopedia.txt"

# 模块名 -> pip 包名
REQUIRED_MODULES = [
    ("dotenv", "python-dotenv"),
    ("openai", "openai"),
    ("gradio", "gradio"),
    ("sklearn", "scikit-learn"),
    ("numpy", "numpy"),
    ("PIL", "pillow"),
]

REQUIRED_ENV_KEYS = [
    "TOKENPLAN_API_KEY",
    "BASE_URL",
    "MODEL",
]

# pip 不可用时，依赖可能就被解压/安装在这些相对目录里
LOCAL_SITE_DIRS = [
    "libs",
    "libs/Lib/site-packages",
    ".venv/Lib/site-packages",
    "venv/Lib/site-packages",
    "env/Lib/site-packages",
    "Lib/site-packages",
]

# 给其它解释器用的一行探测代码（只用标准库）
PROBE_CODE = (
    "import importlib.util as u\n"
    "mods = ['dotenv', 'openai', 'gradio', 'sklearn', 'numpy', 'PIL']\n"
    "ok = []\n"
    "for m in mods:\n"
    "    try:\n"
    "        if u.find_spec(m):\n"
    "            ok.append(m)\n"
    "    except Exception:\n"
    "        pass\n"
    "print('|'.join(ok))\n"
)

_results = []
_missing_modules = []


# ==========================================
# 通用小工具
# ==========================================

def add(level, message):
    """level: OK / WARN / FAIL"""
    _results.append((level, message))
    print("[" + level + "] " + message)


def detail(lines):
    for line in lines:
        print("       " + line)


def run_cmd(args, timeout=30):
    """跑一个外部命令，返回 (rc, 输出)。任何异常都变成 rc 负数，不抛出。"""
    try:
        proc = subprocess.run(
            args,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return -1, "超时（超过 " + str(timeout) + " 秒）"
    except FileNotFoundError:
        return -2, "命令不存在：" + str(args[0])
    except Exception as error:
        return -3, "无法执行：" + str(error)

    output = (proc.stdout or b"").decode("utf-8", "replace").strip()
    return proc.returncode, output


def first_line(text):
    if not text:
        return "（无输出）"
    return text.splitlines()[0].strip()


# ==========================================
# 1. Python 解释器
# ==========================================

def check_python():
    version = ".".join(str(item) for item in sys.version_info[:3])

    if sys.version_info >= (3, 9):
        add("OK", "Python 版本：" + version)
    else:
        add("FAIL", "Python 版本过低：" + version + "，请换 3.9 及以上版本")

    add("OK", "当前解释器：" + sys.executable)

    if getattr(sys, "frozen", False):
        add("WARN", "当前是打包后的可执行文件，不是普通 Python 环境")

    if sys.prefix != sys.base_prefix:
        add("OK", "运行在虚拟环境里：venv = " + sys.prefix)
    else:
        add("OK", "运行在系统解释器里（没有用 venv，不影响使用）")

    bits = "64 位" if sys.maxsize > 2 ** 32 else "32 位"
    add("OK", "解释器位数：" + bits)


# ==========================================
# 2. pip 可用性
# ==========================================

def check_pip():
    rc, output = run_cmd([sys.executable, "-m", "pip", "--version"])

    if rc == 0:
        add("OK", "pip 可用：" + first_line(output))
        return

    add(
        "WARN",
        "当前解释器跑不了 pip（rc=" + str(rc) + "）：" + first_line(output),
    )

    rc2, output2 = run_cmd([sys.executable, "-m", "ensurepip", "--version"])
    if rc2 == 0:
        add(
            "WARN",
            "但标准库自带 ensurepip（" + first_line(output2) + "），可以先执行：",
        )
        detail(["python -m ensurepip --upgrade"])
    else:
        add("WARN", "ensurepip 也不可用，只能走下面的第 2/3/4 条方案")

    add("WARN", "pip 坏了不影响本脚本，下面 4 条是装依赖时的替代方案：")
    detail([
        "方案1：先用标准库修复 pip，再装依赖",
        "       python -m ensurepip --upgrade",
        "       python -m pip install -r requirements.txt",
        "",
        "方案2：用官方 get-pip.py（需要联网，浏览器下载到项目根目录）",
        "       https://bootstrap.pypa.io/get-pip.py",
        "       python get-pip.py",
        "",
        "方案3：在另一台能上网的机器上下好 whl，拷到项目的 wheels/ 目录",
        "       python -m pip install --no-index --find-links wheels -r requirements.txt",
        "       （仍然需要 pip 能用，所以先做方案1或方案2）",
        "",
        "方案4：完全不装，换一个已经装好 gradio 的 Python 来跑 app.py",
        "       本脚本第 4 项会自动帮你找机器上现成的解释器",
        "       （或把 whl 解压到项目 libs/ 目录，本脚本第 3 项支持这种用法）",
    ])


# ==========================================
# 3. 依赖导入
# ==========================================

def preload_local_site_dirs():
    """把项目里可能存在的本地依赖目录加进 sys.path。只影响本进程。"""
    added = []
    for rel in LOCAL_SITE_DIRS:
        path = PROJECT_ROOT / rel
        if path.is_dir():
            if str(path) not in sys.path:
                sys.path.insert(0, str(path))
                added.append(rel)
    if added:
        importlib.invalidate_caches()
        add("OK", "已把本地依赖目录加入搜索路径：" + "、".join(added))
    return added


def check_modules():
    for module_name, package_name in REQUIRED_MODULES:
        try:
            module = importlib.import_module(module_name)
        except Exception as error:
            _missing_modules.append((module_name, package_name, str(error)))
            add(
                "FAIL",
                "缺少依赖 " + package_name + "（import " + module_name + " 失败）："
                + str(error),
            )
            continue

        version = getattr(module, "__version__", "未知版本")
        add("OK", "依赖可用 " + package_name + " = " + str(version))


# ==========================================
# 4. 找机器上其它 Python
# ==========================================

def guess_interpreters():
    """猜测机器上其它 Python 解释器的路径，返回值去重后的列表。"""
    raw = []

    # 4.1 py launcher 注册表列表
    rc, output = run_cmd(["py", "-0p"], timeout=20)
    if rc == 0:
        for line in output.splitlines():
            match = re.search(r"([A-Za-z]:\\[^\r\n]*?python\.exe)", line, re.IGNORECASE)
            if match:
                raw.append(match.group(1))

    # 4.2 常见安装位置
    env = os.environ
    local_appdata = env.get("LOCALAPPDATA")
    if local_appdata:
        try:
            raw.extend(
                str(item)
                for item in sorted(
                    Path(local_appdata, "Programs", "Python").glob("Python3*/python.exe")
                )
            )
        except Exception:
            pass

    for base in ("C:/", "C:/Program Files/", "C:/Program Files (x86)/"):
        try:
            raw.extend(
                str(item) for item in sorted(Path(base).glob("Python3*/python.exe"))
            )
        except Exception:
            pass

    user_profile = env.get("USERPROFILE")
    if user_profile:
        for name in ("anaconda3", "miniconda3", "Anaconda3", "Miniconda3"):
            raw.append(str(Path(user_profile, name, "python.exe")))
            raw.append(str(Path(user_profile, name, "python3.exe")))

    raw.extend([
        "C:/ProgramData/Anaconda3/python.exe",
        "C:/ProgramData/miniconda3/python.exe",
        "C:/ProgramData/Miniconda3/python.exe",
        "/usr/bin/python3",
        "/usr/local/bin/python3",
    ])

    # 去重、去掉当前解释器、只留真实存在的文件
    current = str(Path(sys.executable).resolve()).lower()
    seen = set()
    result = []
    for item in raw:
        try:
            path = Path(item)
        except Exception:
            continue
        if not path.is_file():
            continue
        key = str(path.resolve()).lower()
        if key == current or key in seen:
            continue
        seen.add(key)
        result.append(path)
    return result


def check_other_pythons():
    interpreters = guess_interpreters()

    if not interpreters:
        add("WARN", "没找到机器上其它 Python（py 启动器也没注册），跳过这一项")
        return

    ok_all = []
    checked = 0

    for exe in interpreters:
        if checked >= 6:
            add("WARN", "其它 Python 太多，只检查前 6 个")
            break
        checked += 1

        rc, output = run_cmd([str(exe), "-c", PROBE_CODE], timeout=40)
        if rc != 0:
            add("WARN", "解释器不可用：" + str(exe) + "（" + first_line(output) + "）")
            continue

        installed = [item for item in output.split("|") if item]
        missing = [
            module_name
            for module_name, _package in REQUIRED_MODULES
            if module_name not in installed
        ]

        if not missing:
            ok_all.append(str(exe))
            add("OK", "依赖齐全的解释器：" + str(exe) + "（6/6 都能导入）")
        else:
            add(
                "WARN",
                "解释器 " + str(exe) + " 缺 " + str(len(missing)) + " 个："
                + "、".join(missing),
            )

    if ok_all:
        add("OK", "直接用下面这个解释器跑主程序，可以完全绕开 pip：")
        detail([ok_all[0] + " app.py"])


# ==========================================
# 5. .env 配置
# ==========================================

def read_env_file(path):
    """不依赖 python-dotenv 的最小解析器，依赖没装好时也能查配置。"""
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


def check_env_file():
    env_path = PROJECT_ROOT / ".env"

    if not env_path.exists():
        add("FAIL", "项目根目录缺少 .env，请把 .env.example 复制成 .env 再填值")
        return

    add("OK", "找到 .env：" + str(env_path))

    try:
        env_data = read_env_file(env_path)
    except Exception as error:
        add("FAIL", "无法读取 .env：" + str(error))
        return

    for key in REQUIRED_ENV_KEYS:
        value = env_data.get(key, "").strip()

        if not value:
            add("FAIL", ".env 中缺少字段 " + key)
            continue

        if "your_api_key_here" in value or "你的真实" in value:
            add("FAIL", ".env 中 " + key + " 还是示例值，需要填真实值")
            continue

        if key == "TOKENPLAN_API_KEY":
            add("OK", key + " 已填写：" + mask(value))
        elif key == "BASE_URL":
            if value.startswith("http"):
                add("OK", key + " = " + value)
            else:
                add("WARN", key + " 看起来不是 http(s) 地址：" + value)
        else:
            add("OK", key + " = " + value)


# ==========================================
# 6. 私有知识库
# ==========================================

def check_knowledge():
    data_dir = PROJECT_ROOT / "data"
    if not data_dir.is_dir():
        add("WARN", "没有 data 目录（如果知识库文件放在别处，忽略本条）")

    if not KNOWLEDGE_FILE.exists():
        add(
            "FAIL",
            "私有知识库文件不存在：" + str(KNOWLEDGE_FILE)
            + "（agent/knowledge_base.py 启动时会直接 FileNotFoundError）",
        )
        return

    try:
        text = KNOWLEDGE_FILE.read_text(encoding="utf-8-sig").strip()
    except Exception as error:
        add("FAIL", "无法读取私有知识库：" + str(error))
        return

    if not text:
        add("FAIL", "私有知识库是空文件：" + str(KNOWLEDGE_FILE))
        return

    add("OK", "私有知识库可用：" + str(KNOWLEDGE_FILE) + "，字符数 " + str(len(text)))


# ==========================================
# 7. 语法 + 静态检查
# ==========================================

def collect_targets():
    targets = []

    for name in ("app.py", "test_call.py"):
        path = PROJECT_ROOT / name
        if path.is_file():
            targets.append(path)

    if AGENT_DIR.is_dir():
        targets.extend(sorted(AGENT_DIR.glob("*.py")))
    else:
        add("FAIL", "缺少 agent 目录：" + str(AGENT_DIR))

    if TOOLS_DIR.is_dir():
        targets.extend(sorted(TOOLS_DIR.glob("*.py")))

    return targets


def target_names(node):
    if isinstance(node, ast.Name):
        return {node.id}
    if isinstance(node, (ast.Tuple, ast.List)):
        names = set()
        for element in node.elts:
            names |= target_names(element)
        return names
    if isinstance(node, ast.Starred):
        return target_names(node.value)
    return set()


def collect_local_names(function_node):
    """收集一个函数体内所有被赋值/导入/循环解包出来的名字。"""
    names = set()

    arguments = function_node.args
    for arg in list(arguments.args) + list(arguments.kwonlyargs) + list(arguments.posonlyargs):
        names.add(arg.arg)
    if arguments.vararg:
        names.add(arguments.vararg.arg)
    if arguments.kwarg:
        names.add(arguments.kwarg.arg)

    for node in ast.walk(function_node):
        if isinstance(node, ast.Assign):
            for element in node.targets:
                names |= target_names(element)
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
            names |= target_names(node.target)
        elif isinstance(node, (ast.For, ast.AsyncFor)):
            names |= target_names(node.target)
        elif isinstance(node, ast.withitem):
            if node.optional_vars is not None:
                names |= target_names(node.optional_vars)
        elif isinstance(node, ast.ExceptHandler):
            if node.name:
                names.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                names.add((alias.asname or alias.name).split(".")[0])
        elif isinstance(node, ast.comprehension):
            names |= target_names(node.target)
        elif isinstance(node, ast.NamedExpr):
            names |= target_names(node.target)
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            names.update(node.names)

    return names


def collect_module_names(tree):
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            for element in node.targets:
                names |= target_names(element)
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
            names |= target_names(node.target)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                names.add((alias.asname or alias.name).split(".")[0])
        elif isinstance(node, ast.For):
            names |= target_names(node.target)
    return names


def check_undefined_returns(path, tree):
    """找出 return 了一个本函数没赋值、也没导入的名字（漏字母最典型）。"""
    known = set(dir(builtins)) | collect_module_names(tree)
    problems = []

    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue

        local_names = collect_local_names(node) | known

        for child in ast.walk(node):
            if not isinstance(child, ast.Return) or child.value is None:
                continue
            for name_node in ast.walk(child.value):
                if not isinstance(name_node, ast.Name):
                    continue
                if not isinstance(name_node.ctx, ast.Load):
                    continue
                if name_node.id not in local_names:
                    problems.append(
                        {
                            "file": str(path.relative_to(PROJECT_ROOT)),
                            "line": getattr(name_node, "lineno", 0),
                            "name": name_node.id,
                            "function": node.name,
                        }
                    )

    # 同一个位置可能被重复收集，去重
    seen = set()
    unique = []
    for item in problems:
        key = (item["file"], item["line"], item["name"])
        if key in seen:
            continue
        seen.add(key)
        unique.append(item)
    return unique


def check_syntax():
    targets = collect_targets()

    if not targets:
        add("FAIL", "项目里没找到任何 .py 文件，确认一下是不是在项目根目录执行")
        return

    all_problems = []

    for path in targets:
        try:
            source = path.read_text(encoding="utf-8-sig")
        except Exception as error:
            add("FAIL", "无法读取 " + str(path) + "：" + str(error))
            continue

        try:
            tree = ast.parse(source, filename=str(path))
        except SyntaxError as error:
            add(
                "FAIL",
                "语法错误 " + str(path.relative_to(PROJECT_ROOT))
                + " 第 " + str(error.lineno) + " 行：" + str(error.msg),
            )
            continue

        add("OK", "编译通过 " + str(path.relative_to(PROJECT_ROOT)))

        for problem in check_undefined_returns(path, tree):
            all_problems.append(problem)

    if all_problems:
        add("FAIL", "疑似“return 了没定义的变量”（模型会答不出话，必须修）：")
        for problem in all_problems:
            detail([
                problem["file"] + " 第 " + str(problem["line"]) + " 行，"
                + "函数 " + problem["function"] + " 里 return 了未定义的 "
                + problem["name"]
            ])
        detail(["修法：tools/step1_fix_typo.py 会自动改这一处"])
    else:
        add("OK", "没有发现“return 未定义变量”的问题")

    print("       提示：编译通过不等于逻辑正确。")
    print("       想抓更多漏字母，可以装 pyflakes 后执行 python -m pyflakes .")


# ==========================================
# 主流程
# ==========================================

def main():
    print("=" * 62)
    print("Personal AI Agent 环境自检（无 pip 版 v2）")
    print("项目目录：" + str(PROJECT_ROOT))
    print("=" * 62)

    check_python()
    check_pip()
    preload_local_site_dirs()
    check_modules()
    check_other_pythons()
    check_env_file()
    check_knowledge()
    check_syntax()

    fails = [item for item in _results if item[0] == "FAIL"]
    warns = [item for item in _results if item[0] == "WARN"]
    oks = len(_results) - len(fails) - len(warns)

    print("-" * 62)
    print(
        "结果：OK " + str(oks) + " 项，WARN " + str(len(warns))
        + " 项，FAIL " + str(len(fails)) + " 项"
    )

    if _missing_modules:
        print("缺的依赖：" + "、".join(item[1] for item in _missing_modules))
        print("        这 6 个包是：python-dotenv / openai / gradio / scikit-learn / numpy / pillow")

    if fails:
        print("下一步：按上面 FAIL 逐条修，再重新执行 python check_env.py")
        return 1

    print("下一步：执行 python app.py，然后浏览器打开终端里显示的 http://127.0.0.1:7860")
    return 0


if __name__ == "__main__":
    sys.exit(main())
