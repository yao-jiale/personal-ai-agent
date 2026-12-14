import re
from datetime import datetime
TASK_KEYWORDS = {

    "代码开发": [
        "python", "代码", "程序", "脚本",
        "报错", "bug", "调试", "接口",
        "编程", "终端", "命令", "部署"
    ],

    "学术研究": [
        "论文", "研究", "实验", "文献",
        "SCI", "期刊", "审稿", "课题",
        "国自然", "数据分析", "研究方法"
    ],

    "文字写作": [
        "写作", "撰写", "润色", "改写",
        "仿写", "邮件", "报告", "讲稿",
        "文案", "申请书"
    ],

    "内容翻译": [
        "翻译", "译成", "译为",
        "英文怎么说", "中文怎么说"
    ],

    "内容总结": [
        "总结", "概括", "归纳",
        "提炼", "梳理", "摘要"
    ],

    "知识解释": [
        "什么是", "解释一下", "原理",
        "区别", "为什么", "如何理解"
    ]
}


# ==========================================
# 2. 提取明确标注的信息
# ==========================================

FIELD_PATTERNS = {

    "时间": [
        r"(?:时间|日期|截止时间|完成时间)[:：]\s*([^，。；;\n]+)"
    ],

    "地点": [
        r"(?:地点|位置|城市|地区|目的地)[:：]\s*([^，。；;\n]+)"
    ],

    "人物": [
        r"(?:人物|对象|联系人|相关人员)[:：]\s*([^，。；;\n]+)"
    ],

    "具体要求": [
        r"(?:要求|限制|条件)[:：]\s*([^。；;\n]+)"
    ]
}


# ==========================================
# 3. 时间表达式识别
# ==========================================

TIME_PATTERNS = [

    r"\d{4}年\d{1,2}月\d{1,2}日",

    r"\d{4}[-/]\d{1,2}[-/]\d{1,2}",

    r"\d{1,2}月\d{1,2}日",

    r"今天|明天|后天|昨天|本周|下周|本月|下个月|月底|周末",

]


# ==========================================
# 4. 任务类型判断
# ==========================================

def identify_task_type(text):

    text_lower = text.lower()

    for task_type, keywords in TASK_KEYWORDS.items():

        for keyword in keywords:

            if keyword.lower() in text_lower:

                return task_type

    return "一般问答"


# ==========================================
# 5. 提取字段
# ==========================================

def extract_field(text, patterns):

    results = []

    for pattern in patterns:

        matches = re.findall(
            pattern,
            text,
            flags=re.IGNORECASE
        )

        for match in matches:

            value = match.strip()

            if value and value not in results:

                results.append(value)

    return results


# ==========================================
# 6. 提取时间信息
# ==========================================

def extract_time(text):

    results = []

    for pattern in TIME_PATTERNS:

        matches = re.findall(pattern, text)

        for match in matches:

            if match not in results:

                results.append(match)

    labeled_times = extract_field(
        text,
        FIELD_PATTERNS["时间"]
    )

    for value in labeled_times:

        if value not in results:

            results.append(value)

    return results


# ==========================================
# 7. 完整语义解析
# ==========================================

def parse_user_input(text):

    text = text or ""

    task_type = identify_task_type(text)

    time_info = extract_time(text)

    location_info = extract_field(
        text,
        FIELD_PATTERNS["地点"]
    )

    people_info = extract_field(
        text,
        FIELD_PATTERNS["人物"]
    )

    requirements = extract_field(
        text,
        FIELD_PATTERNS["具体要求"]
    )

    result = {

        "task_type": task_type,

        "time": time_info,

        "location": location_info,

        "people": people_info,

        "requirements": requirements

    }

    return result


# ==========================================
# 8. 构建辅助提示词
# ==========================================

def build_parser_context(parsed):

    context = [
        "以下是系统对当前用户输入进行的辅助结构化识别结果：",
        f"任务类型：{parsed['task_type']}"
    ]

    fields = [

        ("时间信息", parsed["time"]),

        ("地点信息", parsed["location"]),

        ("人物信息", parsed["people"]),

        ("具体要求", parsed["requirements"])

    ]

    for name, values in fields:

        if values:

            context.append(
                f"{name}：{'、'.join(values)}"
            )

    context.append(
        "以上识别结果仅供辅助理解。"
        "未识别的信息不得自行编造。"
        "如果识别结果与用户原始输入不一致，"
        "以用户原始输入为准。"
    )

    return "\n".join(context)


# ==========================================
# 9. 生成网页解析预览
# ==========================================

def format_parse_preview(parsed):

    lines = [

        f"任务类型：{parsed['task_type']}"

    ]

    fields = [

        ("时间", parsed["time"]),

        ("地点", parsed["location"]),

        ("人物", parsed["people"]),

        ("具体要求", parsed["requirements"])

    ]

    for name, values in fields:

        if values:

            lines.append(
                f"{name}：{'、'.join(values)}"
            )

    if len(lines) == 1:

        lines.append(
            "未识别到明确标注的时间、地点、人物或具体要求。"
        )

    return "\n".join(lines)