from pathlib import Path
from typing import Optional


def _resolve_default_sentence_model() -> str:
    local = Path("models") / "paraphrase-multilingual-MiniLM-L12-v2"
    return str(local) if local.exists() else "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


class Settings:
    """全局配置：模型名称、阈值、持久化路径等。"""

    # 预训练句向量模型（多语种且对中文较友好，体积适中）
    sentence_model_name: str = _resolve_default_sentence_model()

    # 预测阈值（余弦相似度），可在训练/预测时覆盖
    default_threshold: float = 0.55

    # 模型工件目录
    artifacts_dir: Path = Path("artifacts")
    models_dir: Path = Path("models")
    data_dir: Path = Path("data")  # 存放上传的Excel语料

    # 文件名约定
    centroids_file: str = "centroids.npy"
    intents_file: str = "intents.txt"
    meta_file: str = "meta.json"


settings = Settings()

# 确保工件目录存在
settings.artifacts_dir.mkdir(parents=True, exist_ok=True)
settings.models_dir.mkdir(parents=True, exist_ok=True)
settings.data_dir.mkdir(parents=True, exist_ok=True)


