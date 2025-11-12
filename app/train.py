from pathlib import Path
from typing import Optional, Tuple
import csv
import io
from datetime import datetime

import pandas as pd
from openpyxl import load_workbook

from .config import settings
from .model import CentroidIntentModel


REQUIRED_COLUMNS = {"text", "intent"}


def _read_any(file_path: Path) -> pd.DataFrame:
    suffix = file_path.suffix.lower()
    if suffix in {".xlsx", ".xls"}:
        # 使用openpyxl直接读取，手动处理header以避免pandas解析错误
        try:
            if suffix == ".xlsx":
                # 使用openpyxl手动读取
                wb = load_workbook(file_path, read_only=True, data_only=True)
                ws = wb.active
                
                # 读取第一行作为header
                header = []
                for cell in ws[1]:
                    value = cell.value
                    header.append(str(value).strip() if value is not None else "")
                
                # 读取数据行
                data_rows = []
                for row in ws.iter_rows(min_row=2, values_only=True):
                    # 转换为列表并处理None值
                    row_list = [str(cell).strip() if cell is not None else "" for cell in row]
                    # 跳过完全空的行
                    if any(cell.strip() for cell in row_list):
                        # 确保行长度与header一致
                        while len(row_list) < len(header):
                            row_list.append("")
                        data_rows.append(row_list[:len(header)])
                
                wb.close()
                
                # 构建DataFrame
                df = pd.DataFrame(data_rows, columns=header)
                return df
            else:
                # .xls 文件使用 xlrd（通过pandas，但指定header=None然后手动处理）
                try:
                    # 先尝试用pandas读取，但指定header=None
                    df = pd.read_excel(file_path, header=None, engine="xlrd")
                    if len(df) == 0:
                        raise ValueError("Excel文件为空")
                    
                    # 第一行作为header
                    header = [str(cell).strip() if pd.notna(cell) else "" for cell in df.iloc[0]]
                    df = df.iloc[1:].copy()  # 跳过第一行
                    df.columns = header
                    return df
                except Exception as e:
                    raise ValueError(f"读取.xls文件失败：{e}")
                    
        except Exception as e:
            # 如果openpyxl读取失败，尝试pandas（可能是CSV伪装成xlsx）
            try:
                return pd.read_csv(
                    file_path,
                    engine="python",
                    header=0,
                    skip_blank_lines=True,
                    on_bad_lines="skip",
                    encoding="utf-8-sig"
                )
            except UnicodeDecodeError:
                try:
                    return pd.read_csv(
                        file_path,
                        engine="python",
                        header=0,
                        skip_blank_lines=True,
                        on_bad_lines="skip",
                        encoding="gbk"
                    )
                except Exception as e2:
                    raise ValueError(
                        f"读取Excel失败：{e}. 尝试按CSV读取也失败：{e2}。"
                        f"请确认文件未损坏且扩展名与实际格式一致。"
                    )
            except Exception as e2:
                raise ValueError(
                    f"读取Excel失败：{e}. 尝试按CSV读取也失败：{e2}。"
                    f"请确认文件未损坏且扩展名与实际格式一致。"
                )
    if suffix == ".csv":
        # 手动读取CSV以避免pandas header解析问题
        try:
            # 尝试UTF-8编码
            try:
                content = file_path.read_text(encoding="utf-8-sig")
            except UnicodeDecodeError:
                # 尝试GBK编码
                content = file_path.read_text(encoding="gbk")
            
            # 使用csv模块手动解析
            lines = [line.strip() for line in content.splitlines() if line.strip()]  # 跳过空行
            if not lines:
                raise ValueError("CSV文件为空")
            
            # 读取第一行作为header
            reader = csv.reader(io.StringIO(content))
            header = next(reader)
            
            # 读取数据行
            data_rows = []
            for row in reader:
                if any(cell.strip() for cell in row):  # 跳过完全空的行
                    # 确保行长度与header一致
                    while len(row) < len(header):
                        row.append("")
                    data_rows.append(row[:len(header)])  # 截断多余列
            
            # 构建DataFrame
            df = pd.DataFrame(data_rows, columns=header)
            return df
            
        except Exception as e:
            # 如果手动解析失败，回退到pandas（但使用更保守的参数）
            try:
                # 尝试使用sep参数明确指定分隔符
                return pd.read_csv(
                    file_path,
                    sep=",",
                    engine="python",
                    header=0,
                    skip_blank_lines=True,
                    on_bad_lines="skip",
                    encoding="utf-8-sig",
                    quotechar='"',
                    quoting=csv.QUOTE_MINIMAL
                )
            except UnicodeDecodeError:
                try:
                    return pd.read_csv(
                        file_path,
                        sep=",",
                        engine="python",
                        header=0,
                        skip_blank_lines=True,
                        on_bad_lines="skip",
                        encoding="gbk",
                        quotechar='"',
                        quoting=csv.QUOTE_MINIMAL
                    )
                except Exception as e2:
                    raise ValueError(f"读取CSV失败：无法解析编码（UTF-8和GBK均失败）。错误：{e2}")
            except Exception as e2:
                raise ValueError(f"读取CSV失败：{e}. 回退到pandas也失败：{e2}")
    raise ValueError("不支持的文件格式，请上传 .xlsx/.xls/.csv")


def load_excel_dataset(file_path: Path) -> Tuple[list[str], list[str]]:
    df = _read_any(file_path)
    
    # 打印读取后的DataFrame信息
    print("=" * 80)
    print(f"读取文件: {file_path}")
    print(f"DataFrame形状: {df.shape} (行数: {df.shape[0]}, 列数: {df.shape[1]})")
    print(f"列名: {list(df.columns)}")
    print(f"列名类型: {[type(c).__name__ for c in df.columns]}")
    print("\nDataFrame内容预览:")
    print(df.to_string())
    print("\nDataFrame详细信息:")
    print(df.info())
    print("=" * 80)

    # 情况1：长表模板（两列：text,intent）
    if REQUIRED_COLUMNS.issubset(set(df.columns)):
        print("检测到长表格式（包含 text 和 intent 列）")
        df = df.dropna(subset=["text", "intent"]).copy()
        df["text"] = df["text"].astype(str).str.strip()
        df["intent"] = df["intent"].astype(str).str.strip()
        df = df[df["text"] != ""]
        texts = df["text"].tolist()
        labels = df["intent"].tolist()
        if len(texts) == 0:
            raise ValueError("有效样本数为0，请检查文本与意图列。")
        print(f"长表格式解析结果: {len(texts)} 个样本")
        print(f"前3个样本: {list(zip(texts[:3], labels[:3]))}")
        return texts, labels

    # 情况2：宽表模板（首行是意图名；每列为该意图的多行语料）
    print("检测到宽表格式（第一行为意图名，每列为该意图的语料）")
    # 做法：对每个列名column作为intent，遍历列内非空单元格作为text
    # 允许存在空列、空单元格，自动跳过
    texts: list[str] = []
    labels: list[str] = []
    # 过滤掉全空列
    candidate_columns = [c for c in df.columns if str(c).strip() != ""]
    if len(candidate_columns) == 0:
        raise ValueError("未检测到任何列，请检查首行是否为意图名。")

    for col in candidate_columns:
        intent_name = str(col).strip()
        if intent_name == "text" or intent_name == "intent":
            # 避免与长表列名混淆
            continue
        series = df[col].dropna().astype(str).str.strip()
        series = series[series != ""]
        for t in series.tolist():
            texts.append(t)
            labels.append(intent_name)

    if len(texts) == 0:
        raise ValueError("有效样本数为0：列名将被视为意图名，请确保各列内含有语料文本。")
    
    print(f"宽表格式解析结果: {len(texts)} 个样本")
    print(f"意图列表: {sorted(set(labels))}")
    print(f"每个意图的样本数: {dict((intent, labels.count(intent)) for intent in set(labels))}")
    print(f"前3个样本: {list(zip(texts[:3], labels[:3]))}")
    print("=" * 80)

    return texts, labels


def train_and_save(
    excel_path: Path,
    artifacts_dir: Optional[Path] = None,
    model_name: Optional[str] = None,
    threshold: Optional[float] = None,
    instance_name: Optional[str] = None,
) -> Path:
    """
    训练并保存模型
    
    Args:
        excel_path: 语料文件路径
        artifacts_dir: 工件根目录（默认为settings.artifacts_dir）
        model_name: Sentence-BERT模型名称（用于编码，如sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2）
        threshold: 预测阈值
        instance_name: 模型实例名称（用于保存目录，如果为None则使用时间戳）
    
    Returns:
        模型保存目录路径
    """
    print("\n" + "=" * 80)
    print("开始训练模型...")
    
    # 如果没有提供实例名称，使用时间戳
    if instance_name is None:
        instance_name = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    print(f"模型实例名称: {instance_name}")
    print(f"Sentence-BERT模型: {model_name or '默认'}")
    print(f"阈值: {threshold or '默认'}")
    
    texts, labels = load_excel_dataset(excel_path)
    
    print(f"\n准备训练，样本总数: {len(texts)}")
    print("创建模型实例...")
    model = CentroidIntentModel(model_name=model_name)
    print(f"模型模式: {model.mode}")
    
    print("开始训练（fit_from_labeled_texts）...")
    try:
        model.fit_from_labeled_texts(texts, labels)
        print("训练完成！")
    except Exception as e:
        print(f"训练过程中出错: {type(e).__name__}: {e}")
        raise
    
    if threshold is not None:
        model.threshold = float(threshold)
        print(f"设置阈值: {model.threshold}")

    # 按实例名称创建子目录保存模型
    base_dir = artifacts_dir or settings.artifacts_dir
    out_dir = base_dir / instance_name
    print(f"\n保存模型到: {out_dir}")
    try:
        model.save(out_dir)
        print("模型保存成功！")
    except Exception as e:
        print(f"保存模型时出错: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        raise
    
    print("=" * 80 + "\n")
    return out_dir


