Personal AI Agent
本地运行的个人智能助手。Gradio 双栏网页（左侧 AI 输出、右侧人类输入）， 支持文字 / 本地图片 / 网页链接三种输入，内置私有知识库检索， 并对每个请求做「语义分割 → 槽位自检 → 执行/澄清/拒绝」三态裁决。

1. 功能
功能	说明
双栏界面	背景图 + 左右两张半透明卡片；左栏 AI 输出（下方有等待转圈），右栏用户输入
文字输入	单轮最多 500 字，实时显示字符数与「需求识别预览」
图片输入	一次最多 5 张，本地校验格式后以 base64 内联发给多模态模型
链接输入	粘贴 URL 或本地 .html/.txt 路径，抓正文当参考材料；链接写在提问里也能自动识别
私有知识库	本地文本 → 自动分块 → TF-IDF 字符 n-gram → 余弦相似度检索 → 拼进系统提示词
对话记忆	近期 10 轮上下文 + 超长后自动压缩成长期摘要，落盘到 data/sessions/
三态裁决	信息不足只问 1~2 个关键问题；触及学术不端/违法/隐私等边界时明确拒绝
失败分类	上游内容审核拦截显示为「本次请求被拒绝」，与真正的程序错误分开
2. 目录结构
personal-ai-agent/
├─ app.py                 主程序：界面、事件绑定、业务流程
├─ verify_clone.py        克隆后自检（离线、不花钱）
├─ check_env.py           早期环境自检（可选，pip 出问题时可用来排查）
├─ requirements.txt
├─ .env                   本地密钥，不进仓库
├─ .env.example           模板，进仓库
├─ .gitignore
├─ assets/
│   └─ bg.jpg             背景图（可选，缺失则用内置渐变）
├─ agent/
│   ├─ __init__.py
│   ├─ api_client.py      模型调用、超时、响应解析、审核拦截识别
│   ├─ memory.py          对话记忆与长期摘要
│   ├─ knowledge_base.py  私有知识库：加载 / 分块 / 检索 / 拼上下文
│   ├─ prompts.py         系统提示词：语义分割 + 槽位自检 + 三态裁决
│   ├─ input_parser.py    粗粒度槽位提取（时间/地点/人物/要求）
│   ├─ task_router.py     按任务类型给回答策略
│   ├─ image_handler.py   图片校验、落盘到 data/uploads/
│   └─ url_loader.py      网页抓取与正文提取（只用标准库）
└─ data/
    ├─ knowledge/         私有知识库，固定文件名 encyclopedia.txt，随仓库提交
    ├─ uploads/           运行期上传的图片（自动创建，不提交）
    ├─ sessions/          会话存档（自动创建，不提交）
    └─ current_session.json  旧版会话文件（不提交）
3. 快速开始（在另一台机器 clone 下来之后）
前置条件：Python 3.10 及以上。gradio==6.31.0 在 PyPI 上要求 >=3.10， 3.9 会直接装不上（verify_clone.py 也会先报 FAIL 拦下来）。

git clone <你的仓库地址>
cd personal-ai-agent
Windows PowerShell：

python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
copy .env.example .env
# 打开 .env 填三个字段，见下节
python verify_clone.py
python app.py
macOS / Linux：

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
python verify_clone.py
python app.py
verify_clone.py 退出码 0 表示「文件齐、依赖齐、能编译、配置有值、知识库能找到」， 这时再 python app.py。终端会出现三行关键信息：

APIClient 初始化成功，模型：intern-s2，超时：600 秒，自动重试：0 次
背景图已载入：...\assets\bg.jpg
样式注入方式：launch(css=...)（Gradio 6 的正确写法）
浏览器打开 http://127.0.0.1:7860。

本次交付实测过的版本组合（Python 3.12）：

包	版本	依据
Python	3.12.13	gradio 6.31.0 的 requires_python 是 >=3.10
gradio	6.31.0	已核对 launch(css=)、click(show_progress=)、Textbox(max_length=)、File(file_count/file_types/type)、Gallery(columns/height/object_fit/preview) 全部存在
openai	3.66.0	client.chat.completions.create 可调用，timeout / max_retries 可用
pillow	12.3.0	gradio 6.31.0 要求 pillow<13，所以 requirements 里留了上界
4. 配置
.env（从 .env.example 复制）

字段	必填	说明
TOKENPLAN_API_KEY	是	模型服务密钥
BASE_URL	是	接口地址，如 https://discovery-api.intern-ai.org.cn/v1
MODEL	是	模型名，如 intern-s2
API_TIMEOUT	否	单次请求超时秒数，默认 600；生成长文本需要这个量级
.env 已在 .gitignore 中，不要提交。 知识库文件不能用环境变量指定：当前版本固定读 data/knowledge/encyclopedia.txt，换名字要改 app.py 一行（见第 5 节）。

5. 私有向量数据库（新增）

agent/vector_db.py 是一个纯标准库的简化向量数据库，一个 JSON 文件就是整张表：

文件：data/vector_db/vectors.json（本地生成，已在 .gitignore 里，不进仓库）
每条记录：chunk_id（主键）、text（原文片段）、vector（256 维语义向量）、metadata
后端：默认 HashingEmbedder（字符 2~4-gram 哈希 + L2 归一化，离线、零依赖）
预留接口：EmbeddingBackend / APIModelEmbedder，以后可换成模型服务的 embeddings
校验：embedder 名字不一致时旧库自动视为空，需要重建（避免不同向量混用）

常用命令：

python agent/vector_db.py               # 自测：没有库就自动建库，打印状态和检索结果
python agent/vector_db.py --rebuild     # 强制从知识库重建整张向量表

启动 app.py 时：检索会优先走向量数据库（语义相似度），
失败或没有命中时自动回退原有的 TF-IDF 知识库（agent/knowledge_base.py），
所以两个后端可以互相兜底，原有功能不受影响。

