from typing import List, Optional
from pydantic import BaseModel, Field


class TrainOptions(BaseModel):
    threshold: Optional[float] = Field(None, description="预测相似度阈值，覆盖默认配置")
    model_name: Optional[str] = Field(None, description="Sentence-BERT模型名")
    instance_name: Optional[str] = Field(None, description="模型实例名称，留空则使用时间戳")


class PredictRequest(BaseModel):
    text: Optional[str] = Field(None, description="单条文本")
    texts: Optional[List[str]] = Field(None, description="批量文本")
    threshold: Optional[float] = Field(None, description="预测阈值，覆盖默认或训练时阈值")
    top_k: int = Field(1, ge=1, description="返回Top-K意图及分数")
    model_instance_name: Optional[str] = Field(None, description="模型实例名称，留空则使用最新模型")


class IntentScore(BaseModel):
    intent: str
    score: float


class PredictItemResult(BaseModel):
    input_text: str
    top_intent: Optional[str]
    top_score: float
    passed_threshold: bool
    candidates: List[IntentScore]


class PredictResponse(BaseModel):
    results: List[PredictItemResult]
    threshold_used: float


