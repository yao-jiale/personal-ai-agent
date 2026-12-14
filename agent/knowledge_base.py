import re

from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer


class PrivateKnowledgeBase:
    """
    Personal AI Agent 私有知识库。

    当前版本采用：
    1. 本地 TXT 百科文本
    2. 自动分块
    3. TF-IDF 字符 n-gram 向量化
    4. 余弦相似度检索

    适合当前“小型单文本知识库”阶段。
    """

    def __init__(
        self,
        knowledge_file=None,
        chunk_size=500,
        chunk_overlap=80
    ):

        project_root = (
            Path(__file__)
            .resolve()
            .parents[1]
        )

        if knowledge_file is None:

            knowledge_file = (
                project_root
                / "data"
                / "knowledge"
                / "encyclopedia.txt"
            )

        self.knowledge_file = Path(
            knowledge_file
        )

        self.chunk_size = max(
            200,
            int(chunk_size)
        )

        self.chunk_overlap = max(
            0,
            min(
                int(chunk_overlap),
                self.chunk_size // 2
            )
        )

        self.raw_text = ""

        self.chunks = []

        self.vectorizer = None

        self.chunk_matrix = None

        self._load_and_build()

    # ======================================
    # 1. 加载知识库
    # ======================================

    def _load_and_build(self):

        if not self.knowledge_file.exists():

            raise FileNotFoundError(
                "未找到私有知识库文件："
                f"{self.knowledge_file}"
            )

        self.raw_text = (
            self.knowledge_file
            .read_text(
                encoding="utf-8-sig"
            )
            .strip()
        )

        if not self.raw_text:

            raise ValueError(
                "私有知识库文件为空。"
            )

        self.chunks = self._split_text(
            self.raw_text
        )

        if not self.chunks:

            raise ValueError(
                "私有知识库未生成有效知识片段。"
            )

        self._build_vectors()

    # ======================================
    # 2. 清洗文本
    # ======================================

    @staticmethod
    def _clean_text(text):

        text = str(
            text or ""
        )

        text = (
            text.replace(
                "\r\n",
                "\n"
            )
            .replace(
                "\r",
                "\n"
            )
        )

        text = re.sub(
            r"[ \t]+",
            " ",
            text
        )

        text = re.sub(
            r"\n{3,}",
            "\n\n",
            text
        )

        return text.strip()

    # ======================================
    # 3. 文本分块
    # ======================================

    def _split_text(self, text):

        text = self._clean_text(
            text
        )

        paragraphs = [
            paragraph.strip()
            for paragraph in re.split(
                r"\n\s*\n",
                text
            )
            if paragraph.strip()
        ]

        chunks = []

        for paragraph in paragraphs:

            if len(paragraph) <= self.chunk_size:

                chunks.append(
                    paragraph
                )

                continue

            start = 0

            paragraph_length = len(
                paragraph
            )

            while start < paragraph_length:

                end = min(
                    start + self.chunk_size,
                    paragraph_length
                )

                # 尽量在中文句号等位置切断
                if end < paragraph_length:

                    search_start = max(
                        start,
                        end - 120
                    )

                    boundary = max(
                        paragraph.rfind(
                            "。",
                            search_start,
                            end
                        ),
                        paragraph.rfind(
                            "！",
                            search_start,
                            end
                        ),
                        paragraph.rfind(
                            "？",
                            search_start,
                            end
                        ),
                        paragraph.rfind(
                            "\n",
                            search_start,
                            end
                        )
                    )

                    if boundary > start:

                        end = (
                            boundary + 1
                        )

                chunk = paragraph[
                    start:end
                ].strip()

                if chunk:

                    chunks.append(
                        chunk
                    )

                if end >= paragraph_length:

                    break

                start = max(
                    end - self.chunk_overlap,
                    start + 1
                )

        return chunks

    # ======================================
    # 4. 构建向量
    # ======================================

    def _build_vectors(self):

        self.vectorizer = (
            TfidfVectorizer(
                analyzer="char",
                ngram_range=(2, 4),
                lowercase=False,
                sublinear_tf=True,
                norm="l2"
            )
        )

        self.chunk_matrix = (
            self.vectorizer.fit_transform(
                self.chunks
            )
        )

    # ======================================
    # 5. 重新加载知识库
    # ======================================

    def reload(self):

        self._load_and_build()

    # ======================================
    # 6. 相似度检索
    # ======================================

    def search(
        self,
        query,
        top_k=3,
        min_score=0.05
    ):

        query = self._clean_text(
            query
        )

        if not query:

            return []

        if (
            not isinstance(
                top_k,
                int
            )
            or top_k < 1
        ):

            raise ValueError(
                "top_k 必须是大于等于1的整数。"
            )

        query_vector = (
            self.vectorizer.transform(
                [query]
            )
        )

        # 因为向量已做 L2 归一化，
        # 点积即为余弦相似度
        scores = (
            self.chunk_matrix
            @ query_vector.T
        ).toarray().ravel()

        ranked_indices = (
            scores.argsort()[::-1]
        )

        results = []

        for index in ranked_indices:

            score = float(
                scores[index]
            )

            if score < min_score:

                continue

            results.append({
                "chunk_id": int(index),
                "score": score,
                "content": self.chunks[index]
            })

            if len(results) >= top_k:

                break

        return results

    # ======================================
    # 7. 构建 RAG 上下文
    # ======================================

    def build_context(
        self,
        query,
        top_k=3,
        min_score=0.05
    ):

        results = self.search(
            query=query,
            top_k=top_k,
            min_score=min_score
        )

        if not results:

            return ""

        blocks = []

        for order, item in enumerate(
            results,
            start=1
        ):

            blocks.append(
                f"[知识片段 {order}]\n"
                f"{item['content']}"
            )

        return (
            "以下内容来自本地私有知识库。"
            "回答时应优先依据这些内容；"
            "如果知识库没有提供某项信息，"
            "不要把猜测说成知识库事实。\n\n"
            + "\n\n".join(
                blocks
            )
        )

    # ======================================
    # 8. 获取知识库状态
    # ======================================

    def get_status(self):

        return {
            "file": str(
                self.knowledge_file
            ),
            "characters": len(
                self.raw_text
            ),
            "chunks": len(
                self.chunks
            ),
            "vectorizer": (
                "TF-IDF char n-gram"
            )
        }


# ==========================================
# 9. 独立测试
# ==========================================

if __name__ == "__main__":

    kb = PrivateKnowledgeBase()

    print(
        "知识库状态："
    )

    print(
        kb.get_status()
    )

    question = (
        "战斗母舰怎么判断胜负？"
    )

    print(
        "\n测试问题："
    )

    print(
        question
    )

    print(
        "\n检索结果："
    )

    results = kb.search(
        question,
        top_k=3
    )

    for item in results:

        print(
            f"\n相似度："
            f"{item['score']:.4f}"
        )

        print(
            item["content"]
        )