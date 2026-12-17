"""
agent/vector_db.py
Personal AI Agent —— 私人向量数据库（简化版）

用 MySQL 类比（给只学过 MySQL 的同学）：

    MySQL                         本文件（向量数据库）
    -------------------------     ------------------------------------------
    一个数据库                     data/vector_db/vectors.json 一个文件
    一张表                         records 列表
    一行记录                      一个 {chunk_id, text, vector, metadata}
    主键 chunk_id                  chunk_id（同一个 id 重复写入会覆盖）
    TEXT 列                        text（原文片段，检索命中后给模型看）
    BLOB / 向量列                  vector（384 个小数，表示这段文字的"语义坐标"）
    附加列                         metadata（来源文件、片段序号等）
    建索引                         embedding（把文字算成向量）
    WHERE 条件 / 全文 LIKE         search() 按余弦相似度排序
    INSERT / UPDATE                add()
    DELETE                         delete()
    TRUNCATE TABLE                 clear()
    mysqldump / 导出文件           _save() 写出 vectors.json

和普通关键词搜索的区别：
    关键词搜索只认"字面相同"；比如问"怎么判断胜负"，
    原文写的是"游戏胜负由摧毁率判定"，字面不完全相同就可能搜不到。
    向量数据库先把每段话算成一串数字（语义向量），
    再算两个向量方向有多接近（余弦相似度），
    所以"意思接近"的片段也能排在前面。

当前版本的特点（为了"本地运行、零额外依赖"）：
    1. 默认用 HashingEmbedder：字符 2~4-gram → 哈希到固定维度 → L2 归一化。
       完全是纯 Python 标准库，不需要下载模型、不需要联网。
    2. 预留 EmbeddingBackend 接口：以后想换成"调模型服务算向量"
       （例如 SK 密钥对应的网关如果提供 embeddings 接口），
       只要实现一个 embed(text) 方法，再把 VECTORDB_BACKEND 改掉即可，
       上层的 add / search / build_context 一行都不用动。
    3. 数据全部落在本地 data/vector_db/vectors.json，不上传任何服务器；
       SK 密钥（.env）不会出现在向量库里，也不会被提交到 git。
"""

import json
import os
import sys

from pathlib import Path


# ==========================================
# 1. 小工具（稳定哈希 / 文本归一化）
# ==========================================

# 注意：不能用 Python 自带的 hash()，它每个进程启动都会换盐，
# 那样这次存下来的向量下次算就对不上了。这里手写一个稳定哈希。
def stable_hashing(text):

    h = 2166136137

    for ch in str(text or ""):

        h = h ^ ord(ch)

        # 大素数乘法再取模，防溢出，同时保持结果稳定
        h = (h * 16777613) % 2147483647

    return h


def clean_text(text):

    text = str(text or "")

    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # 压缩多余空格（逐字符拼，不依赖 re）
    out = []
    last_space = False

    for ch in text:

        if ch == " " or ch == "\t":

            if last_space:
                continue

            last_space = True
            out.append(" ")

        elif ch == "\n":

            last_space = False
            out.append("\n")

        else:

            last_space = False
            out.append(ch)

    return "".join(out).strip()


def l2_normalize(vector):

    total = 0.0

    for value in vector:

        total += value * value

    if total <= 0.0:

        return vector

    norm = total ** 0.5

    return [value / norm for value in vector]


# ==========================================
# 2. 嵌入后端接口（可替换）
# ==========================================

class EmbeddingBackend:
    """
    嵌入后端的统一接口。

    想换后端（比如调网关的 embeddings 接口）时：
      1. 新建一个类，继承本类；
      2. 实现 name / dim / embed(text)；
      3. 在 app.py 或下方 get_embedder() 里按 .env 的 VECTORDB_BACKEND 选它。
    其它代码不认识具体后端，只认这三个成员。
    """

    name = "base"
    dim = 0

    def embed(self, text):
        """输入一段文字，返回一个长度为 dim 的 float 列表。"""
        raise NotImplementError("子类需要实现 embed(text)。")


class HashingEmbedder(EmbeddingBackend):
    """
    默认后端：字符 2~4-gram 特征哈希（纯标准库、离线、确定性）。

    做法：
      - 把文字切成连续的 2 字、3 字、4 字片段（中文字符 n-gram）；
      - 每个片段用 stable_hashing 映射到 [0, dim) 的一个位置，
        并按哈希奇偶决定 +1 / -1（减少碰撞时的方向偏差）；
      - 3 字、4 字权重略高，因为它们更像"词"；
      - 最后整体 L2 归一化，这样点积就等于余弦相似度。
    """

    def __init__(self, dim=256):

        self.name = "hashing-char-ngram"
        self.dim = int(dim)

    def embed(self, text):

        text = clean_text(text)

        vector = [0.0] * self.dim

        if not text:

            return vector

        length = len(text)

        ngam_min = 2
        ngam_max = 4

        for n in range(ngam_min, ngam_max + 1):

            weight = 1.0 if n == 2 else 1.35

            for start in range(0, max(0, length - n + 1)):

                gram = text[start:start + n]

                if not gram.strip():

                    continue

                h = stable_hashing(gram)

                index = h % self.dim

                sign = 1.0 if ((h // self.dim) % 2) == 0 else -1.0

                vector[index] += sign * weight

        return l2_normalize(vector)


class APIModelEmbedder(EmbeddingBackend):
    """
    【预留接口】用模型服务算向量的后端（当前未启用）。

    用途：
        以后如果想把"字符哈希向量"升级成"真正的语义向量"
        （例如调网关的 /embeddings 接口，把文字转成 1024/515 维向量），
        就实现这个类，不需要动 VectorDatabase。

    需要补的事情（已标好位置）：
        1. 在 embed(text) 里用 .env 的 TOKENPLAN_API_KEY / BASE_URL
           调服务方的 embeddings 接口，拿回向量列表；
        2. 把返回的向量做 l2_normalize；
        3. 在 .env 里写 VECTORDB_BACKEND=api，再在 get_embedder() 里
           按环境变量返回 APIModelEmbedder 实例。

    安全提醒：
        SK 密钥只从本地 .env 读，只发给你自己配置的 BASE_URL，
        不写进 data/vector_db/vectors.json，也不会进 git。
    """

    def __init__(self):

        self.name = "api-embeddings"
        self.dim = 1024  # 按服务方实际维度改

    def embed(self, text):

        raise NotImplementError(
            "APIModelEmbedder 是预留接口，当前版本未启用。"
            "默认使用 HashingEmbedder（离线、零依赖）。"
            "要启用真实语义向量，请在 embed() 里接入网关的 embeddings 接口，"
            "并在 .env 里设置 VECTORDB_BACKEND=api。"
        )


def get_embedder(bakend_name=None):
    """按名称选后端；默认 hashing。"""

    if bakend_name is None:

        bakend_name = "hashing"

    bakend_name = str(bakend_name).strip().lower()

    if bakend_name == "api":

        return APIModelEmbedder()

    return HashingEmbedder()


# ==========================================
# 3. 向量数据库本体
# ==========================================

class VectorDatabase:
    """
    本地向量数据库：一个 JSON 文件就是整个库。

    主要方法（可以对照 MySQL 记）：
        add(chunk_id, text, metadata)     插入 / 覆盖一行，并算向量
        delete(chunk_id)                  删除一行
        clear()                           清空整表
        count()                           行数
        search(query, top_k, min_score)   按语义相似度查最接近的几行
        build_context(query, ...)         检索并拼成可直接塞进提示词的文本
        build_from_knowledge(...)         从 data/knowledge/encyclopedia.txt
                                          重建成整表（一键建库）
        get_status()                      状态（路径、行数、后端、维度）
        reload()                          从磁盘重新读
    """

    def __init__(
        self,
        db_file=None,
        knowledge_file=None,
        bakend_name=None,
        dim=256
    ):

        # 没显式传后端时，看 .env 里的 VECTORDB_BACKEND（可选）；
        # 不填或填错一律退回本地哈希后端。
        if bakend_name is None:

            bakend_name = (
                (os.getenv("VECTORDB_BACKEND") or "")
                .strip()
                .lower()
            )

            if not bakend_name:

                bakend_name = "hashing"

        project_root = Path(__file__).resolve().parents[1]

        if db_file is None:

            db_file = project_root / "data" / "vector_db" / "vectors.json"

        if knowledge_file is None:

            knowledge_file = (
                project_root / "data" / "knowledge" / "encyclopedia.txt"
            )

        self.db_file = Path(db_file)

        self.knowledge_file = Path(knowledge_file)

        self.embedder = get_embedder(bakend_name)

        if type(self.embedder) is HashingEmbedder:

            self.embedder = HashingEmbedder(dim=dim)

        self.dim = self.embedder.dim

        self.records = []

        self._load()

    # --------------------------------------
    # 3.1 读取 / 保存（对应 MySQL 的 SELECT / 导出）
    # --------------------------------------

    def _load(self):

        if not self.db_file.exists():

            return

        try:

            text = self.db_file.read_text(encoding="utf-8")

            if not text.strip():

                return

            data = json.loads(text)

            if type(data) is not dict:

                return

            # 维度或后端变了（比如从哈希换成真实向量），旧向量不能混用，
            # 这时当作空库，等重建。
            if data.get("embedder") != self.embedder.name:

                print(
                    "向量数据库：检测到后端变化（"
                    + str(data.get("embedder"))
                    + " -> " + self.embedder.name
                    + "），旧库视为空，可执行重建。"
                )

                self.records = []

                return

            records = data.get("records", [])

            if type(records) is not list:

                records = []

            valid = []

            for item in records:

                if type(item) is not dict:

                    continue

                if not item.get("chunk_id"):

                    continue

                if type(item.get("vector")) is not list:

                    continue

                if len(item.get("vector")) != self.dim:

                    continue

                valid.append(item)

            self.records = valid

        except Exception as error:

            print("向量数据库读取失败（按空库处理）：", error)

            self.records = []

    def _save(self):

        self.db_file.parent.mkdir(parents=True, exist_ok=True)

        data = {
            "version": 1,
            "embedder": self.embedder.name,
            "dim": self.dim,
            "desc": (
                "Personal AI Agent 本地向量数据库；"
                "每行是一个知识片段及它的语义向量，纯本地运行。"
            ),
            "records": self.records
        }

        temp_path = self.db_file.with_suffix(".json.tmp")

        temp_path.write_text(
            json.dumps(data, ensure_ascii=False),
            encoding="utf-8"
        )

        temp_path.replace(self.db_file)

    def reload(self):

        self.records = []

        self._load()

    # --------------------------------------
    # 3.2 增删清（INSERT / DELETE / TRUNCATE）
    # --------------------------------------

    def _index_of(self, chuk_id):

        index = 0

        while index < len(self.records):

            if str(self.records[index].get("chunk_id")) == str(chuk_id):

                return index

            index += 1

        return -1

    def add(self, chuk_id, text, metadata=None):

        chuk_id = str(chuk_id).strip()

        if not chuk_id:

            raise ValueError("chunk_id 不能为空。")

        text = clean_text(text)

        vector = self.embedder.embed(text)

        # 向量保留 5 位小数，文件不至于太大
        vector = [round(float(value), 5) for value in vector]

        record = {
            "chunk_id": chuk_id,
            "text": text,
            "vector": vector,
            "metadata": metadata if type(metadata) is dict else {}
        }

        index = self._index_of(chuk_id)

        if index >= 0:

            self.records[index] = record

        else:

            self.records.append(record)

        self._save()

        return record

    def delete(self, chuk_id):

        index = self._index_of(chuk_id)

        if index < 0:

            return False

        del self.records[index]

        self._save()

        return True

    def clear(self):

        self.records = []

        self._save()

    def count(self):

        return len(self.records)

    # --------------------------------------
    # 3.3 取文本 / 分词（建库用）
    # --------------------------------------

    def _split_text(self, text, chunk_size=500, chunk_overlap=80):
        """
        把整篇知识库文本切成知识片段。

        对应 MySQL 场景里"按 500 字一条拆成多行插入"。
        规则与知识库一致：短段直接一段一行；
        长段每 500 字切一次，尽量在句号 / 换行处断，
        相邻片段留 80 字重叠，避免一句话被切断找不到。
        """

        text = clean_text(text)

        # 按空行分段（逐行处理，不靠 re）
        paragraphs = []
        current_lines = []

        for line in text.split("\n"):

            if not line.strip():

                if current_lines:

                    paragraphs.append("\n".join(current_lines).strip())

                    current_lines = []

            else:

                current_lines.append(line.strip())

        if current_lines:

            paragraphs.append("\n".join(current_lines).strip())

        chunks = []

        for paragraph in paragraphs:

            if not paragraph:

                continue

            if len(paragraph) <= chunk_size:

                chunks.append(paragraph)

                continue

            start = 0
            length = len(paragraph)

            while start < length:

                end = min(start + chunk_size, length)

                if end < length:

                    # 往回找句号 / 换行，最多回看 120 字
                    search_start = max(start, end - 120)

                    boundary = -1

                    for mark in ("。", "！", "？", "\n"):

                        pos = paragraph.rfind(mark, search_start, end)

                        if pos > boundary:

                            boundary = pos

                    if boundary > start:

                        end = boundary + 1

                chunk = paragraph[start:end].strip()

                if chunk:

                    chunks.append(chunk)

                if end >= length:

                    break

                start = max(end - chunk_overlap, start + 1)

        return chunks

    # --------------------------------------
    # 3.4 一键建库（从知识库文本重建整表）
    # --------------------------------------

    def build_from_knowledge(self):

        if not self.knowledge_file.exists():

            raise FileNotFoundError(
                "未找到知识库文件：" + str(self.knowledge_file)
            )

        raw_text = self.knowledge_file.read_text(encoding="utf-8").strip()

        if not raw_text:

            raise ValueError("知识库文件为空，无法建立向量数据库。")

        chunks = self._split_text(raw_text)

        if not chunks:

            raise ValueError("知识库没有切出有效片段。")

        source_name = self.knowledge_file.name

        records = []

        index = 1

        for chunk in chunks:

            chuk_id = "kb-" + ("0000" + str(index))[-4:]

            vector = self.embedder.embed(chunk)

            vector = [round(float(value), 5) for value in vector]

            records.append({
                "chunk_id": chuk_id,
                "text": chunk,
                "vector": vector,
                "metadata": {
                    "source": source_name,
                    "index": index
                }
            })

            index += 1

        self.records = records

        self._save()

        print(
            "向量数据库已建立：" + str(len(records))
            + " 条向量 -> " + str(self.db_file)
        )

        return len(records)

    # --------------------------------------
    # 3.5 相似度检索（SELECT ... ORDER BY 相似度）
    # --------------------------------------

    def search(self, query, top_k=3, min_score=0.05):

        query = clean_text(query)

        if not query:

            return []

        if type(top_k) is not int or top_k < 1:

            raise ValueError("top_k 必须是大于等于1的整数。")

        query_vector = self.embedder.embed(query)

        # 两边都已 L2 归一化，点积就是余弦相似度
        scored = []

        index = 0

        while index < len(self.records):

            record = self.records[index]

            vector = record.get("vector") or []

            if len(vector) == len(query_vector):

                score = 0.0

                for position in range(len(query_vector)):

                    score += query_vector[position] * float(vector[position])

            else:

                score = 0.0

            if score >= min_score:

                scored.append({
                    "chunk_id": record.get("chunk_id"),
                    "score": float(score),
                    "content": record.get("text", ""),
                    "metadata": record.get("metadata", {})
                })

            index += 1

        scored.sort(key=lambda item: item["score"], reverse=True)

        return scored[:top_k]

    # --------------------------------------
    # 3.6 拼成提示词上下文（和知识库同一接口）
    # --------------------------------------

    def build_context(self, query, top_k=3, min_score=0.05):

        results = self.search(
            query=query,
            top_k=top_k,
            min_score=min_score
        )

        if not results:

            return ""

        blocks = []

        order = 1

        for item in results:

            blocks.append(
                "[向量知识片段 " + str(order) + "]"
                "（相似度 " + ("%.3f" % item["score"]) + "）\n"
                + item["content"]
            )

            order += 1

        return (
            "以下内容来自本地私有向量数据库。"
            "回答时应优先依据这些内容；"
            "如果向量数据库没有提供某项信息，"
            "不要把猜测说成向量库事实。\n\n"
            + "\n\n".join(blocks)
        )

    # --------------------------------------
    # 3.7 状态
    # --------------------------------------

    def get_status(self):

        return {
            "file": str(self.db_file),
            "records": len(self.records),
            "dim": self.dim,
            "embedder": self.embedder.name
        }


# ==========================================
# 4. 独立自测（python agent/vector_db.py）
#    先建库 → 查一条 → 打印结果与状态
# ==========================================

if __name__ == "__main__":

    print("=" * 56)
    print("Personal AI Agent 向量数据库自测")
    print("=" * 56)

    db = VectorDatabase()

    if db.count() == 0:

        print("库是空的，先从知识库建库……")

        db.build_from_knowledge()

    print("状态：", db.get_status())

    question = "战斗母舰怎么判断胜负？"

    print("\n测试问题：" + question)

    results = db.search(question, top_k=3)

    if not results:

        print("没有命中（可以适当降低 min_score）")

    for item in results:

        print(
            "\n[" + str(item["chunk_id"]) + "] "
            "相似度 " + ("%.4f" % item["score"])
        )

        print(item["content"][:160])

    if "--rebuild" in sys.argv:

        print("\n--rebuild：强制重建……")

        print("重建条数：", db.build_from_knowledge())
