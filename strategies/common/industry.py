"""行业 / 金融股识别 + 银行专项质量数据（资本充足率 / 拨备覆盖率）。

设计要点（point-in-time 友好、可复现）：
- 行业分类：东方财富行业板块「银行」「非银金融」成分，联网落地到
  data_cache/financial_symbols.json；无网时回退到内置静态列表
  （A 股银行/非银集合稳定，极少变动，仅作兜底）。
- 银行专项指标（CAR / 拨备 / 不良）：data_cache/bank_financials.json。
  当前 akshare 该版本无直接「资本充足率」接口（bank_fjcf_table_detail 是行政处罚），
  故以 JSON 缓存为主：用户联网后用 `python -m strategies.common.industry refresh`
  刷新行业成分，银行专项指标则需用自有数据源填充 bank_financials.json
  （见 refresh_bank_financials 内 _SCHEMA 注释），填充后「质量门银行分支」自动激活。
- 无银行专项数据时，银行仍享受 **FCF 覆盖门豁免**（不再被无意义的自由现金流覆盖
  误杀），CAR / 拨备门自动跳过。
"""
from __future__ import annotations

import json
from datetime import date, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / "data_cache"
FIN_SYM_CACHE = CACHE_DIR / "financial_symbols.json"
BANK_FIN_CACHE = CACHE_DIR / "bank_financials.json"

# 离线兜底（联网刷新后覆盖）。仅作无网时仍可识别金融股。
STATIC_BANKS = {
    # 国有行 + 股份行 + 城商行 + 农商行
    "601398", "601939", "601288", "601988", "601328", "601658", "600036", "601998",
    "600000", "600016", "601166", "000001", "601818", "600015", "601169", "601009",
    "002142", "600919", "601229", "600926", "601825", "601077", "601577", "601838",
    "601997", "002936", "002948", "002966", "600928", "601187", "002958", "601860",
    "601128", "600908", "002839", "603323", "002807", "601528", "601665", "001227",
    "601963",
}
STATIC_NONBANK = {
    # 券商
    "600030", "601688", "601211", "600837", "600999", "000776", "601881", "000166",
    "600958", "601377", "002736", "601788", "601995", "601066", "601901", "600061",
    "601198", "000783", "002673", "601555", "600109", "601099", "000750", "002926",
    "601990", "600155", "601236", "002797", "600369", "601375", "000686", "002500",
    # 保险
    "601318", "601628", "601601", "601336", "601319",
    # 信托 / 多元金融
    "600816", "000563", "000987", "600705", "000666", "002670",
}

# bank_financials.json 单条记录 schema（自有数据源填充示例）：
# {
#   "601398": [
#     {"date": "2023-12-31", "car": 0.189, "pcr": 2.14, "npl": 0.0134},
#     {"date": "2024-12-31", "car": 0.191, "pcr": 2.20, "npl": 0.0126}
#   ],
#   ...
# }
# car = 资本充足率(总)；pcr = 拨备覆盖率；npl = 不良率。均为小数(0.189=18.9%)。


def _norm_sym(sym: str) -> str:
    return str(sym).replace("sh", "").replace("sz", "").replace("bj", "").upper()


def _parse_date(v):
    if isinstance(v, (date, datetime)):
        return v if isinstance(v, date) and not isinstance(v, datetime) else v.date()
    return datetime.strptime(str(v)[:10], "%Y-%m-%d").date()


def load_financial_symbols(force_online: bool = False) -> dict:
    """返回 {'bank': [...], 'nonbank': [...]}（6 位代码，已去前缀）。"""
    if FIN_SYM_CACHE.exists() and not force_online:
        try:
            return json.loads(FIN_SYM_CACHE.read_text())
        except Exception:
            pass
    bank, nonbank = set(), set()
    try:
        import akshare as ak
        for name, target in (("银行", bank), ("非银金融", nonbank)):
            df = ak.stock_board_industry_cons_em(symbol=name)
            col = "代码" if "代码" in df.columns else df.columns[0]
            for c in df[col].astype(str):
                target.add(_norm_sym(c))
    except Exception as e:
        print(f"  [industry] 联网取行业成分失败({e})，用静态兜底")
        bank, nonbank = set(STATIC_BANKS), set(STATIC_NONBANK)
    out = {"bank": sorted(bank), "nonbank": sorted(nonbank)}
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        FIN_SYM_CACHE.write_text(json.dumps(out, ensure_ascii=False, indent=2))
    except Exception:
        pass
    return out


_FIN = load_financial_symbols()
_BANK = set(_FIN["bank"])
_NONBANK = set(_FIN["nonbank"])


def is_bank(sym) -> bool:
    return _norm_sym(sym) in _BANK


def is_financial(sym) -> bool:
    return _norm_sym(sym) in (_BANK | _NONBANK)


def is_bank_fn_factory():
    """返回 (symbol)->bool，供引擎直接传入。"""
    return is_bank


def is_financial_fn_factory():
    return is_financial


def load_bank_financials(force_online: bool = False) -> dict:
    """返回 {norm_symbol: [{date, car, pcr, npl}, ...]}。"""
    if BANK_FIN_CACHE.exists() and not force_online:
        try:
            return json.loads(BANK_FIN_CACHE.read_text())
        except Exception:
            pass
    return refresh_bank_financials()


def refresh_bank_financials() -> dict:
    """联网刷新银行专项指标。

    当前 akshare 版本无直接「资本充足率 / 拨备覆盖率」接口，故默认返回空 dict。
    接入方式（任选）：
      (a) 用自有数据源（Wind / 巨潮 / 银行年报）按 _SCHEMA 填充
          data_cache/bank_financials.json 后，本函数原样返回该文件；
      (b) 待 akshare 更新对应接口后，在此循环拉取并写入缓存。
    返回 dict 并写入缓存（空也可以，引擎会优雅降级为「仅 FCF 豁免」）。
    """
    data = {}
    if BANK_FIN_CACHE.exists():
        try:
            data = json.loads(BANK_FIN_CACHE.read_text())
        except Exception:
            data = {}
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        BANK_FIN_CACHE.write_text(json.dumps(data, ensure_ascii=False, indent=2))
    except Exception:
        pass
    return data


def bank_fin_fn_factory():
    """返回 (symbol, as_of)->{car,pcr,npl}|None（point-in-time 取最新报告期）。"""
    data = load_bank_financials()

    def fn(sym, as_of):
        s = _norm_sym(sym)
        rows = data.get(s)
        if not rows:
            return None
        try:
            ad = as_of.date() if isinstance(as_of, datetime) else as_of
        except Exception:
            ad = as_of
        best = None
        for r in rows:
            try:
                rd = _parse_date(r.get("date"))
            except Exception:
                continue
            if rd <= ad and (best is None or rd >= best[0]):
                best = (rd, r)
        if best is None:
            return None
        r = best[1]
        return {"car": r.get("car"), "pcr": r.get("pcr"), "npl": r.get("npl")}

    return fn


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "refresh":
        load_financial_symbols(force_online=True)
        refresh_bank_financials()
        print("[industry] 已刷新行业成分缓存（银行专项指标需自备数据源填充）")
    else:
        print(json.dumps(load_financial_symbols(), ensure_ascii=False, indent=2))
