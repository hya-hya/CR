"""采集流、存档、对局输入和运行环境指纹共用的严格 JSON 读取。"""

from collections.abc import Iterable, Iterator
import json
import math
from pathlib import Path


def _unique_mapping(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"重复的 JSON 字段：{key}")
        result[key] = value
    return result


def _finite_float(token: str) -> float:
    # 同时拦截非标准常量和普通指数写法溢出的无穷值。
    value = float(token)
    if not math.isfinite(value):
        raise ValueError(f"JSON 数值不是有限数：{token}")
    return value


def _decode(text: str, location: str):
    try:
        return json.loads(text, object_pairs_hook=_unique_mapping,
                          parse_constant=_finite_float, parse_float=_finite_float)
    except (ValueError, RecursionError) as error:
        raise ValueError(f"{location} JSON 无法解析：{error}") from error


def read_evidence(path: Path):
    return _decode(path.read_text(encoding="utf-8"), str(path))


def evidence_rows(lines: Iterable[str], source: str | Path) -> Iterator[dict]:
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        location = f"{source}:{number}"
        row = _decode(line, location)
        if not isinstance(row, dict):
            raise ValueError(f"{location} JSONL 行必须为对象")
        yield row
