import json
import os
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from numpy.typing import NDArray
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
import joblib

from .config import settings


class CentroidIntentModel:
    """基于Sentence-BERT嵌入的类中心意图模型。"""

    def __init__(self, model_name: str | None = None):
        self.model_name = model_name or settings.sentence_model_name
        self.mode: str = "tfidf" if (self.model_name or "").lower() == "offline-tfidf" else "sbert"
        self.encoder: SentenceTransformer | None = None
        self.tfidf: TfidfVectorizer | None = None
        self.intents: List[str] | None = None
        self.centroids: NDArray[np.float32] | None = None
        self.threshold: float = settings.default_threshold

    # ---------- 训练 ----------
    def fit_from_labeled_texts(self, texts: List[str], labels: List[str]) -> None:
        assert len(texts) == len(labels) and len(texts) > 0
        if self.mode == "sbert":
            print("  初始化 SentenceTransformer 编码器...")
            self._ensure_encoder()
            print(f"  开始编码 {len(texts)} 个文本...")
            embeddings = self.encoder.encode(texts, batch_size=64, show_progress_bar=False, normalize_embeddings=True)
            print(f"  ✓ 编码完成，嵌入向量形状: {embeddings.shape}")
        else:
            self.tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
            X = self.tfidf.fit_transform(texts)
            embeddings = normalize(X, norm="l2", copy=False)
        label_to_vecs: Dict[str, List[NDArray[np.float32]]] = {}
        if self.mode == "sbert":
            for vec, y in zip(embeddings, labels):
                label_to_vecs.setdefault(y, []).append(vec.astype(np.float32))
        else:
            for i, y in enumerate(labels):
                vec = embeddings[i].toarray()[0].astype(np.float32)
                label_to_vecs.setdefault(y, []).append(vec)

        intents = sorted(label_to_vecs.keys())
        centroids = []
        for intent in intents:
            vs = np.vstack(label_to_vecs[intent])
            centroids.append(vs.mean(axis=0))

        self.intents = intents
        self.centroids = np.vstack(centroids).astype(np.float32)

    # ---------- 推理 ----------
    def predict(self, inputs: List[str], top_k: int = 1) -> Tuple[List[List[int]], List[List[float]]]:
        self._ensure_ready()
        if self.mode == "sbert":
            embs = self.encoder.encode(inputs, batch_size=64, show_progress_bar=False, normalize_embeddings=True)
        else:
            assert self.tfidf is not None
            X = self.tfidf.transform(inputs)
            embs = normalize(X, norm="l2", copy=False).toarray()
        sims = cosine_similarity(embs, self.centroids)  # (N, C)
        # 取Top-K索引与分数
        top_k = max(1, min(top_k, sims.shape[1]))
        top_idx = np.argsort(-sims, axis=1)[:, :top_k]
        top_scores = np.take_along_axis(sims, top_idx, axis=1)
        return top_idx.tolist(), top_scores.tolist()

    # ---------- 持久化 ----------
    def save(self, dir_path: Path) -> None:
        self._ensure_ready()
        dir_path.mkdir(parents=True, exist_ok=True)

        print(f"  保存 centroids: 形状={self.centroids.shape}, 类型={self.centroids.dtype}")
        try:
            np.save(dir_path / settings.centroids_file, self.centroids)
            print(f"  ✓ centroids.npy 保存成功")
        except Exception as e:
            print(f"  ✗ 保存 centroids.npy 失败: {type(e).__name__}: {e}")
            raise
        
        print(f"  保存 intents: {len(self.intents)} 个意图")
        (dir_path / settings.intents_file).write_text("\n".join(self.intents), encoding="utf-8")
        print(f"  ✓ intents.txt 保存成功")
        
        meta = {"model_name": self.model_name, "threshold": self.threshold, "mode": self.mode}
        (dir_path / settings.meta_file).write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"  ✓ meta.json 保存成功")
        
        if self.mode == "tfidf":
            assert self.tfidf is not None
            print(f"  保存 tfidf_vectorizer...")
            try:
                joblib.dump(self.tfidf, dir_path / "tfidf_vectorizer.joblib")
                print(f"  ✓ tfidf_vectorizer.joblib 保存成功")
            except Exception as e:
                print(f"  ✗ 保存 tfidf_vectorizer.joblib 失败: {type(e).__name__}: {e}")
                raise

    def load(self, dir_path: Path) -> None:
        centroids_path = dir_path / settings.centroids_file
        intents_path = dir_path / settings.intents_file
        meta_path = dir_path / settings.meta_file
        if not centroids_path.exists() or not intents_path.exists() or not meta_path.exists():
            raise FileNotFoundError("模型工件不完整，请先训练。")

        print(f"  加载 centroids.npy...")
        try:
            self.centroids = np.load(centroids_path)
            print(f"  ✓ centroids 加载成功: 形状={self.centroids.shape}")
        except Exception as e:
            print(f"  ✗ 加载 centroids.npy 失败: {type(e).__name__}: {e}")
            import traceback
            traceback.print_exc()
            raise
        
        self.intents = intents_path.read_text(encoding="utf-8").splitlines()
        print(f"  ✓ intents 加载成功: {len(self.intents)} 个意图")
        
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.model_name = meta.get("model_name", settings.sentence_model_name)
        self.threshold = float(meta.get("threshold", settings.default_threshold))
        self.mode = meta.get("mode", "sbert")
        
        if self.mode == "tfidf":
            vec_path = dir_path / "tfidf_vectorizer.joblib"
            if not vec_path.exists():
                raise FileNotFoundError("缺少 tfidf_vectorizer.joblib")
            print(f"  加载 tfidf_vectorizer.joblib...")
            try:
                self.tfidf = joblib.load(vec_path)
                print(f"  ✓ tfidf_vectorizer 加载成功")
            except Exception as e:
                print(f"  ✗ 加载 tfidf_vectorizer.joblib 失败: {type(e).__name__}: {e}")
                raise
        else:
            self._ensure_encoder()

    # ---------- 内部工具 ----------
    def _ensure_encoder(self) -> None:
        if self.mode == "sbert" and self.encoder is None:
            print(f"  加载 SentenceTransformer 模型: {self.model_name}")
            
            # 尝试多种方式加载模型，解决 safetensors 问题
            # 方法1: 通过环境变量禁用 safetensors
            original_env = os.environ.get("SAFETENSORS_FAST_GPU", None)
            try:
                os.environ["SAFETENSORS_FAST_GPU"] = "0"  # 禁用 safetensors 的快速路径
            except:
                pass
            
            load_methods = [
                # 方法1: 尝试使用 transformers 的参数禁用 safetensors
                {
                    "name": "禁用 safetensors (通过 transformers 参数)",
                    "kwargs": {
                        "trust_remote_code": False,
                        "device": "cpu",
                    },
                    "transformers_kwargs": {
                        "use_safetensors": False  # 传递给 transformers
                    }
                },
                # 方法2: 默认方式
                {
                    "name": "默认方式",
                    "kwargs": {
                        "trust_remote_code": False,
                        "device": "cpu"
                    },
                    "transformers_kwargs": {}
                }
            ]
            
            last_error = None
            for i, method in enumerate(load_methods, 1):
                try:
                    print(f"  尝试方法 {i}: {method['name']}...")
                    
                    # 如果指定了 transformers_kwargs，需要通过 model_kwargs 传递
                    kwargs = method['kwargs'].copy()
                    if method.get('transformers_kwargs'):
                        # SentenceTransformer 可能不支持直接传递，尝试通过其他方式
                        # 先尝试直接传递
                        try:
                            self.encoder = SentenceTransformer(
                                self.model_name,
                                **kwargs,
                                **method['transformers_kwargs']
                            )
                        except TypeError:
                            # 如果不支持这些参数，尝试默认方式
                            self.encoder = SentenceTransformer(
                                self.model_name,
                                **kwargs
                            )
                    else:
                        self.encoder = SentenceTransformer(
                            self.model_name,
                            **kwargs
                        )
                    
                    print(f"  ✓ 模型加载成功（使用方法 {i}）")
                    # 恢复环境变量
                    if original_env is not None:
                        os.environ["SAFETENSORS_FAST_GPU"] = original_env
                    elif "SAFETENSORS_FAST_GPU" in os.environ:
                        del os.environ["SAFETENSORS_FAST_GPU"]
                    return
                except Exception as e:
                    last_error = e
                    error_msg = str(e)
                    print(f"  ✗ 方法 {i} 失败: {type(e).__name__}")
                    if "safetensor" in error_msg.lower() or "header too large" in error_msg.lower():
                        print(f"    原因: safetensors 解析错误")
                    continue
            
            # 恢复环境变量
            if original_env is not None:
                os.environ["SAFETENSORS_FAST_GPU"] = original_env
            elif "SAFETENSORS_FAST_GPU" in os.environ:
                del os.environ["SAFETENSORS_FAST_GPU"]
            
            # 所有方法都失败了
            print(f"\n  ✗ 所有加载方法都失败了")
            print(f"  最后错误: {type(last_error).__name__}: {last_error}")
            
            print("\n" + "=" * 80)
            print("模型加载失败，建议的解决方案：")
            print("\n【推荐】方案1: 使用 TF-IDF 模式（无需模型，快速测试）")
            print("  - 在训练时，模型名称填写: offline-tfidf")
            print("  - 这个模式不需要下载大模型，适合快速测试和开发")
            print("  - TF-IDF 模式对中文也有不错的效果")
            print("\n方案2: 检查并修复模型文件")
            model_path = Path(self.model_name) if Path(self.model_name).exists() else None
            if model_path and model_path.exists():
                print(f"  - 模型路径: {model_path}")
                # 检查关键文件
                key_files = ["model.safetensors", "pytorch_model.bin", "config.json"]
                print("  - 检查关键文件:")
                for f in key_files:
                    file_path = model_path / f
                    if file_path.exists():
                        size = file_path.stat().st_size
                        print(f"    ✓ {f} 存在 ({size:,} 字节)")
                    else:
                        print(f"    ✗ {f} 缺失")
                print("  - 如果文件缺失或不完整，请删除模型目录重新下载:")
                print(f"    Remove-Item -Recurse -Force {model_path}")
            print("\n方案3: 更新相关库")
            print("  pip install --upgrade safetensors transformers sentence-transformers")
            print("\n方案4: 使用 HuggingFace 镜像站重新下载")
            print("  $env:HF_ENDPOINT = 'https://hf-mirror.com'")
            print("  然后重新运行训练")
            print("=" * 80 + "\n")
            
            import traceback
            traceback.print_exc()
            raise last_error

    def _ensure_ready(self) -> None:
        assert self.intents is not None and self.centroids is not None, "模型尚未训练/加载"
        self._ensure_encoder()


