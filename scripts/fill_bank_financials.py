"""填充 / 校验 data_cache/bank_financials.json（银行专项质量指标）。

〔#6 金融股分支〕div_cycle / dividend_crash 的质量门对银行**豁免 FCF 覆盖门**；
若本文件提供 CAR(资本充足率) / PCR(拨备覆盖率)，质量门自动改卡：
  资本充足率 >= bank_car_min(默认 10.5%)、拨备覆盖率 >= bank_pcr_min(默认 150%)。
无数据时银行仅享 FCF 豁免、CAR/拨备门跳过（优雅降级，不报错）。

--------------------------------------------------------------------------
数据格式（bank_financials.json）
--------------------------------------------------------------------------
{
  "601398": [                                  # 6 位代码，去 sh/sz/bj 前缀
    {"date": "2023-12-31", "car": 0.190, "pcr": 2.14, "npl": 0.0136},
    {"date": "2024-12-31", "car": 0.192, "pcr": 2.20, "npl": 0.0134}
  ],
  ...
}
  car = 资本充足率(总)，小数：0.190 = 19.0%
  pcr = 拨备覆盖率，  小数：2.14  = 214%
  npl = 不良贷款率，  小数：0.0136 = 1.36%
每只票可放多期，引擎按 as_of 取「报告期 <= as_of」的最新一期（point-in-time）。

--------------------------------------------------------------------------
用法
--------------------------------------------------------------------------
  # 0) 联网一键拉取全部银行（东财 F10 主要指标，含公告日→天然 point-in-time）
  python scripts/fill_bank_financials.py fetch

  # 1) 生成带示例数据的模板（不覆盖已有文件，除非加 --force）
  python scripts/fill_bank_financials.py template
  python scripts/fill_bank_financials.py template --force

  # 2) 从 CSV 批量导入（列：symbol,date,car,pcr,npl；car/pcr/npl 可写百分数或小数）
  python scripts/fill_bank_financials.py import banks.csv
  python scripts/fill_bank_financials.py import banks.csv --replace   # 覆盖同票旧数据

  # 3) 校验现有 JSON（schema / 数值范围 / 日期）
  python scripts/fill_bank_financials.py validate

  # 4) 覆盖率统计（多少家银行、多少报告期、对照行业成分缺哪些）
  python scripts/fill_bank_financials.py stats

CSV 数值兼容：car/pcr/npl 既可写小数(0.19 / 2.14 / 0.0136)，也可写百分数
(19 / 214 / 1.36)——脚本按阈值自动归一（见 _norm_ratio 注释）。
"""
from __future__ import annotations

import csv
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / "data_cache"
BANK_FIN = CACHE_DIR / "bank_financials.json"

# 示例数据：几家代表性银行的近似年报值（**仅示例，请以官方年报核对后替换**）。
# 目的是给出正确格式 + 合理量级，方便直接扩展。
SAMPLE = {
    "601398": [  # 工商银行
        {"date": "2022-12-31", "car": 0.1926, "pcr": 2.093, "npl": 0.0138},
        {"date": "2023-12-31", "car": 0.1910, "pcr": 2.139, "npl": 0.0136},
        {"date": "2024-12-31", "car": 0.1939, "pcr": 2.147, "npl": 0.0134},
    ],
    "601939": [  # 建设银行
        {"date": "2022-12-31", "car": 0.1842, "pcr": 2.416, "npl": 0.0138},
        {"date": "2023-12-31", "car": 0.1815, "pcr": 2.397, "npl": 0.0137},
        {"date": "2024-12-31", "car": 0.1969, "pcr": 2.336, "npl": 0.0134},
    ],
    "600036": [  # 招商银行
        {"date": "2022-12-31", "car": 0.1777, "pcr": 4.509, "npl": 0.0096},
        {"date": "2023-12-31", "car": 0.1788, "pcr": 4.377, "npl": 0.0095},
        {"date": "2024-12-31", "car": 0.1912, "pcr": 4.117, "npl": 0.0095},
    ],
}


def _norm_sym(sym: str) -> str:
    return str(sym).replace("sh", "").replace("sz", "").replace("bj", "").upper().strip()


def _norm_ratio(v, kind: str):
    """把 car/pcr/npl 归一为小数。

    - car(资本充足率)：>1 视为百分数 → /100（19 → 0.19）
    - pcr(拨备覆盖率)：>10 视为百分数 → /100（214 → 2.14；已是 2.14 则不动）
    - npl(不良率)：    >1 视为百分数 → /100（1.36 → 0.0136）
    空 / 无法解析 → None。
    """
    if v is None or v == "":
        return None
    try:
        x = float(v)
    except Exception:
        return None
    if kind == "car":
        return x / 100.0 if x > 1 else x
    if kind == "pcr":
        return x / 100.0 if x > 10 else x
    if kind == "npl":
        return x / 100.0 if x > 1 else x
    return x


def _load() -> dict:
    if BANK_FIN.exists():
        try:
            return json.loads(BANK_FIN.read_text())
        except Exception as e:
            print(f"  [警告] 现有 JSON 解析失败({e})，视为空")
    return {}


def _save(data: dict):
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    # 每票内部按 date 升序，方便阅读与 point-in-time 取用
    for sym, rows in data.items():
        rows.sort(key=lambda r: str(r.get("date", "")))
    BANK_FIN.write_text(json.dumps(data, ensure_ascii=False, indent=2))
    print(f"  已写入 {BANK_FIN}（{len(data)} 家银行）")


def _secucode(sym: str) -> str:
    """6 位代码 → 东财 SECUCODE（601398 → 601398.SH）。"""
    s = _norm_sym(sym)
    if s.startswith(("6", "9")):
        return f"{s}.SH"
    if s.startswith(("8", "4")):
        return f"{s}.BJ"
    return f"{s}.SZ"


def cmd_fetch():
    """联网从东财 F10「主要财务指标」拉取全部银行的 CAR/核心一级/拨备覆盖率。

    - 数据源：datacenter-web.eastmoney.com RPT_F10_FINANCE_MAINFINADATA
      （NEWCAPITALADER=资本充足率%、HXYJBCZL=核心一级%、BLDKBBL=拨备覆盖率%）。
    - **point-in-time**：date 存 NOTICE_DATE（公告日），引擎按「公告日<=as_of」
      取最新一期，杜绝报告期前视（年报公告晚于报告期 ~4 个月）。
    - report_date 另存报告期备查；npl 该报表无字段，留 None（非硬门，无影响）。
    """
    import time
    import requests
    sys.path.insert(0, str(ROOT))
    from strategies.common import industry as IND
    banks = sorted(IND.load_financial_symbols().get("bank", []))
    if not banks:
        print("  行业成分为空，先跑 python -m strategies.common.industry refresh")
        return
    url = "https://datacenter-web.eastmoney.com/api/data/v1/get"
    data = _load()
    ok, fail = 0, []
    for i, sym in enumerate(banks, 1):
        params = {
            "reportName": "RPT_F10_FINANCE_MAINFINADATA",
            "columns": "SECUCODE,REPORT_DATE,REPORT_TYPE,NOTICE_DATE,"
                       "NEWCAPITALADER,HXYJBCZL,BLDKBBL",
            "filter": f'(SECUCODE="{_secucode(sym)}")',
            "pageSize": 200, "pageNumber": 1,
            "sortColumns": "REPORT_DATE", "sortTypes": "1",
        }
        try:
            j = requests.get(url, params=params, timeout=15).json()
            rows = (j.get("result") or {}).get("data") or []
        except Exception as e:
            fail.append(f"{sym}: {e}")
            continue
        recs = []
        for r in rows:
            car = _norm_ratio(r.get("NEWCAPITALADER"), "car")
            pcr = _norm_ratio(r.get("BLDKBBL"), "pcr")
            if car is None and pcr is None:
                continue
            # 源数据清洗：拨备充足(>100%)的银行 CAR 不可能 <5%（如交行 2012 年报
            # 东财原值 1.96、真实 14.07%）→ 置 None（引擎对 None 不施门，不误杀）
            if car is not None and car < 0.05 and (pcr or 0) > 1.0:
                car = None
            notice = str(r.get("NOTICE_DATE") or r.get("REPORT_DATE") or "")[:10]
            recs.append({
                "date": notice,                              # 公告日（PIT 生效日）
                "report_date": str(r.get("REPORT_DATE", ""))[:10],
                "car": car,
                "car_t1": _norm_ratio(r.get("HXYJBCZL"), "car"),  # 核心一级
                "pcr": pcr,
                "npl": None,
            })
        if recs:
            data[_norm_sym(sym)] = recs
            ok += 1
        else:
            fail.append(f"{sym}: 无有效记录")
        if i % 10 == 0:
            print(f"  进度 {i}/{len(banks)} ...")
        time.sleep(0.3)  # 限速防封
    _save(data)
    print(f"  拉取成功 {ok}/{len(banks)} 家；失败 {len(fail)}：{fail[:10]}")


def cmd_template(force: bool):
    if BANK_FIN.exists() and not force:
        print(f"  {BANK_FIN} 已存在。加 --force 覆盖为示例模板，或用 import/validate。")
        return
    _save(dict(SAMPLE))
    print("  已生成示例模板（工行/建行/招行近似值，请以官方年报核对后替换/扩展）。")


def cmd_import(csv_path: str, replace: bool):
    p = Path(csv_path)
    if not p.exists():
        print(f"  找不到 CSV：{p}")
        return
    data = _load()
    added, updated = 0, 0
    with p.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        need = {"symbol", "date"}
        if not need.issubset({c.strip().lower() for c in (reader.fieldnames or [])}):
            print(f"  CSV 需含列 symbol,date[,car,pcr,npl]；实际：{reader.fieldnames}")
            return
        # 大小写不敏感取列
        for raw in reader:
            row = {k.strip().lower(): v for k, v in raw.items()}
            sym = _norm_sym(row.get("symbol", ""))
            d = str(row.get("date", "")).strip()[:10]
            if not sym or not d:
                continue
            try:
                datetime.strptime(d, "%Y-%m-%d")
            except Exception:
                print(f"  跳过非法日期：{sym} {d}")
                continue
            rec = {"date": d,
                   "car": _norm_ratio(row.get("car"), "car"),
                   "pcr": _norm_ratio(row.get("pcr"), "pcr"),
                   "npl": _norm_ratio(row.get("npl"), "npl")}
            if replace or sym not in data:
                if sym not in data:
                    data[sym] = []
            rows = data.setdefault(sym, [])
            # 同 (sym,date) 去重覆盖
            hit = next((r for r in rows if str(r.get("date"))[:10] == d), None)
            if hit:
                hit.update(rec)
                updated += 1
            else:
                rows.append(rec)
                added += 1
    _save(data)
    print(f"  导入完成：新增 {added} 期，更新 {updated} 期。")


def cmd_validate() -> bool:
    if not BANK_FIN.exists():
        print(f"  {BANK_FIN} 不存在（银行仅享 FCF 豁免，CAR/拨备门跳过）。先跑 template 生成。")
        return False
    data = _load()
    ok, errs = 0, []
    for sym, rows in data.items():
        if _norm_sym(sym) != sym:
            errs.append(f"{sym}: 代码含前缀/未规范（应为纯 6 位）")
        if not isinstance(rows, list) or not rows:
            errs.append(f"{sym}: 记录须为非空列表")
            continue
        for r in rows:
            d = str(r.get("date", ""))[:10]
            try:
                datetime.strptime(d, "%Y-%m-%d")
            except Exception:
                errs.append(f"{sym} {d}: 日期非法")
            car, pcr, npl = r.get("car"), r.get("pcr"), r.get("npl")
            # 范围放宽以容纳真实历史：2006-09 拨备覆盖率普遍 <150%（平安 43% 为真值）；
            # 早年 CAR 也可低至 ~2%（150% 底线 2010 年才设立）
            if car is not None and not (0.01 < car < 0.5):
                errs.append(f"{sym} {d}: car={car} 越界（期望 0.01~0.5 小数）")
            if pcr is not None and not (0.1 < pcr < 15):
                errs.append(f"{sym} {d}: pcr={pcr} 越界（期望 0.1~15 小数，如 2.14）")
            if npl is not None and not (0 <= npl < 0.2):
                errs.append(f"{sym} {d}: npl={npl} 越界（期望 0~0.2 小数）")
            ok += 1
    print(f"  校验记录 {ok} 条；错误 {len(errs)} 条。")
    for e in errs[:50]:
        print(f"    - {e}")
    return not errs


def cmd_stats():
    data = _load()
    n_bank = len(data)
    n_rows = sum(len(v) for v in data.values())
    print(f"  已填充银行 {n_bank} 家，报告期合计 {n_rows} 期。")
    # 对照行业成分，报告缺哪些银行
    try:
        sys.path.insert(0, str(ROOT))
        from strategies.common import industry as IND
        banks = set(IND._FIN.get("bank", []))
        have = {_norm_sym(s) for s in data}
        missing = sorted(banks - have)
        print(f"  行业成分银行共 {len(banks)} 家，已覆盖 {len(banks & have)} 家，"
              f"缺 {len(missing)} 家。")
        if missing:
            print(f"    缺失示例（前 20）：{missing[:20]}")
    except Exception as e:
        print(f"  （行业成分对照不可用：{e}）")


def main():
    args = sys.argv[1:]
    cmd = args[0] if args else "help"
    force = "--force" in args
    replace = "--replace" in args
    if cmd == "fetch":
        cmd_fetch()
    elif cmd == "template":
        cmd_template(force)
    elif cmd == "import":
        pos = [a for a in args[1:] if not a.startswith("--")]
        if not pos:
            print("  用法：import <csv_path> [--replace]")
            return
        cmd_import(pos[0], replace)
    elif cmd == "validate":
        ok = cmd_validate()
        sys.exit(0 if ok else 1)
    elif cmd == "stats":
        cmd_stats()
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
