from pathlib import Path
from typing import List, Optional
from datetime import datetime
import json

from fastapi import FastAPI, UploadFile, File, HTTPException, Request, Form
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from .config import settings
from .model import CentroidIntentModel
from .schemas import PredictRequest, PredictResponse, PredictItemResult, IntentScore, TrainOptions
from .train import train_and_save


app = FastAPI(title="NLU Intent Service", version="1.0.0")

templates = Jinja2Templates(directory="templates")
app.mount("/static", StaticFiles(directory="static"), name="static")
def _base_result(code: int, message: str, data: Optional[any] = None) :
    return {"code": code, "msg": message, "data": data}

def _success_result(data: Optional[any] = None) :
    return _base_result(0, "success", data)

def _error_result(code: int, message: str) :
    return _base_result(code, message, None)

def _list_trained_models() -> List[dict]:
    """列出所有已训练的模型"""
    models = []
    if not settings.artifacts_dir.exists():
        return models
    
    for model_dir in settings.artifacts_dir.iterdir():
        if not model_dir.is_dir():
            continue
        
        # 检查是否是有效的模型目录（包含meta.json）
        meta_path = model_dir / settings.meta_file
        if not meta_path.exists():
            continue
        
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            models.append({
                "name": model_dir.name,
                "model_name": meta.get("model_name", "未知"),
                "threshold": meta.get("threshold", settings.default_threshold),
                "mode": meta.get("mode", "sbert"),
                "created_at": datetime.fromtimestamp(model_dir.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
            })
        except Exception:
            continue
    
    # 按创建时间倒序排序
    models.sort(key=lambda x: x["created_at"], reverse=True)
    return models


def _load_runtime_model(model_instance_name: Optional[str] = None) -> CentroidIntentModel:
    """加载指定名称的模型，如果未指定则加载最新的模型"""
    if model_instance_name:
        model_dir = settings.artifacts_dir / model_instance_name
        if not model_dir.exists():
            raise HTTPException(status_code=404, detail=f"模型 '{model_instance_name}' 不存在")
    else:
        # 加载最新的模型
        models = _list_trained_models()
        if not models:
            raise HTTPException(status_code=400, detail="没有可用的模型，请先训练模型")
        model_dir = settings.artifacts_dir / models[0]["name"]
    
    model = CentroidIntentModel()
    try:
        model.load(model_dir)
    except FileNotFoundError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return model


@app.get("/health")
def health():
    return _success_result("ok")


# ------------------ Web 管理页 ------------------

def _list_excels() -> List[str]:
    return [
        p.name for p in list(settings.data_dir.glob("*.xls*")) + list(settings.data_dir.glob("*.csv"))
        if p.is_file()
    ]


@app.get("/")
def ui_home(request: Request):
    excels = sorted(_list_excels())
    models = _list_trained_models()
    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "excels": excels,
            "models": models,
            "artifacts_dir": str(settings.artifacts_dir.resolve()),
        },
    )


@app.post("/ui/upload")
async def ui_upload(file: UploadFile = File(...)):
    if not file.filename.lower().endswith((".xlsx", ".xls", ".csv")):
        raise HTTPException(status_code=400, detail="仅支持 .xlsx/.xls/.csv 文件")
    target = settings.data_dir / file.filename
    content = await file.read()
    target.write_bytes(content)
    return RedirectResponse(url="/", status_code=303)


@app.post("/ui/train")
async def ui_train(
    filename: str = Form(...),
    threshold: str | None = Form(None),
    model_name: str | None = Form(None),
    instance_name: str | None = Form(None),
):
    excel_path = settings.data_dir / filename
    if not excel_path.exists():
        raise HTTPException(status_code=404, detail="指定的语料文件不存在")

    # 将可选的字符串阈值安全转换为float或None（空串/空白 -> None）
    th_val = None
    if threshold is not None:
        t = threshold.strip()
        if t != "":
            try:
                th_val = float(t)
            except ValueError:
                raise HTTPException(status_code=400, detail="阈值应为数字，例如0.55")

    # 处理实例名称（如果为空或空白，则使用None，让train_and_save使用时间戳）
    instance = None
    if instance_name is not None:
        instance = instance_name.strip()
        if instance == "":
            instance = None

    try:
        train_and_save(
            excel_path,
            artifacts_dir=settings.artifacts_dir,
            model_name=model_name or None,
            threshold=th_val,
            instance_name=instance,
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"训练失败: {e}")
    return RedirectResponse(url="/", status_code=303)


@app.post("/ui/delete")
async def ui_delete(filename: str = Form(...)):
    target = settings.data_dir / filename
    if target.exists():
        try:
            target.unlink()
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"删除失败: {e}")
    return RedirectResponse(url="/", status_code=303)


@app.post("/train")
async def train(
    file: UploadFile = File(...), 
    options: TrainOptions | None = None,
):
    if not file.filename.lower().endswith((".xlsx", ".xls", ".csv")):
        raise HTTPException(status_code=400, detail="仅支持 .xlsx/.xls/.csv 文件")

    # 将上传文件保存到临时路径
    tmp_path = settings.artifacts_dir / f"upload_{file.filename}"
    content = await file.read()
    tmp_path.write_bytes(content)

    # 处理实例名称（从options中获取，如果为None则使用时间戳）
    instance = options.instance_name if options and options.instance_name else None

    try:
        out_dir = train_and_save(
            tmp_path,
            artifacts_dir=settings.artifacts_dir,
            model_name=(options.model_name if options else None),
            threshold=(options.threshold if options else None),
            instance_name=instance,
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"训练失败: {e}")
    finally:
        try:
            tmp_path.unlink(missing_ok=True)
        except Exception:
            pass

    return _success_result({"message": "训练完成", "artifacts_dir": str(out_dir), "instance_name": out_dir.name})


def _do_predict(
    text: Optional[str] = None,
    texts: Optional[List[str]] = None,
    threshold: Optional[float] = None,
    top_k: int = 1,
    model_instance_name: Optional[str] = None,
) -> PredictResponse:
    """执行预测的内部函数"""
    # 组合输入
    inputs: List[str] = []
    if text:
        inputs.append(text)
    if texts:
        inputs.extend(texts)
    
    if not inputs:
        raise HTTPException(status_code=400, detail="必须提供text或texts")
    
    # 处理模型实例名称（如果为空或空白，则使用None，加载最新模型）
    instance = None
    if model_instance_name is not None:
        instance = model_instance_name.strip()
        if instance == "":
            instance = None
    
    model = _load_runtime_model(instance)
    threshold_used = threshold if threshold is not None else model.threshold

    top_idx, top_scores = model.predict(inputs, top_k=top_k)

    results: List[PredictItemResult] = []
    for text, idxs, scores in zip(inputs, top_idx, top_scores):
        pairs = [IntentScore(intent=model.intents[i], score=float(s)) for i, s in zip(idxs, scores)]
        best = pairs[0]
        passed = best.score >= threshold_used
        results.append(
            PredictItemResult(
                input_text=text,
                top_intent=(best.intent if passed else None),
                top_score=float(best.score),
                passed_threshold=passed,
                candidates=pairs,
            )
        )

    return PredictResponse(results=results, threshold_used=float(threshold_used))


def _process_form_data(
    text: str | None  ,
    texts: str | None ,
    threshold: str | None ,
    top_k: str = "1",
    model_instance_name: str |  None = None,
):
    texts_list = None
    if texts:
        try:
            texts_list = json.loads(texts)
            if not isinstance(texts_list, list):
                raise ValueError("texts必须是JSON数组格式")
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"texts格式错误: {e}")
    
    # 处理阈值
    th_val = None
    if threshold is not None:
        th_str = threshold.strip()
        if th_str != "":
            try:
                th_val = float(th_str)
            except ValueError:
                raise HTTPException(status_code=400, detail="阈值应为数字")
    
    # 处理top_k
    try:
        top_k_val = int(top_k) if top_k else 1
        if top_k_val < 1:
            top_k_val = 1
    except ValueError:
        top_k_val = 1
    
    return text, texts_list, th_val, top_k_val, model_instance_name

@app.post("/predict", response_model=PredictResponse)
def predict(
    text: str | None = Form(None),
    texts: str | None = Form(None),
    threshold: str | None = Form(None),
    top_k: str | None = Form("1"),
    model_instance_name: str | None = Form(None),
):
    """
    预测接口，支持Form表单提交（用于Web UI）
    可以通过text（单条）或texts（多条，JSON字符串）提供输入
    """
    # 处理texts（如果是JSON字符串格式）
    
    text, texts_list, th_val, top_k_val, model_instance_name = _process_form_data(text, texts, threshold, top_k, model_instance_name)
    return _do_predict(
        text=text,
        texts=texts_list if texts_list else None,
        threshold=th_val,
        top_k=top_k_val,
        model_instance_name=model_instance_name,
    )


@app.post("/api/predict" )
def predict_api(req: PredictRequest):
    """
    预测接口，支持JSON格式（用于API调用）
    model_instance_name可以通过请求体中的model_instance_name字段传递
    """
    text, texts_list, th_val, top_k_val, model_instance_name = _process_form_data(req.text, req.texts, req.threshold, req.top_k, req.model_instance_name)
    return _success_result( _do_predict(
        text=text,
        texts=texts_list if texts_list else None,
        threshold=th_val,
        top_k=top_k_val,
        model_instance_name=model_instance_name,
    ))

@app.get("/api/models")
def list_models():
    """列出所有已训练的模型"""
    models = _list_trained_models()
    return _success_result(models)


@app.get("/api/train")
def list_models():
    pass
