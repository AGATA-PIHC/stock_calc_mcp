"""MCP server: wrapper tipis di atas Stock Calculation API V2 (stock_calc_lapi)."""
import json
import logging
import math
import os
import re
import time
from collections import deque
from datetime import date
from typing import Literal

import httpx
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

BASE_URL = os.getenv("STOCKCALC_BASE_URL", "http://localhost:8010")
TIMEOUT = float(os.getenv("STOCKCALC_TIMEOUT", "120"))
RATE_LIMIT = int(os.getenv("STOCKCALC_RATE_LIMIT", "30"))  # panggilan tool per menit
HOLDING_PCT = 0.05

# Audit ke stderr (stdout dipakai protokol stdio) dan opsional ke file. Hanya metadata, tanpa nilai data.
audit = logging.getLogger("stockcalc.audit")
audit.setLevel(logging.INFO)
audit.addHandler(logging.StreamHandler())
if os.getenv("STOCKCALC_AUDIT_LOG"):
    audit.addHandler(logging.FileHandler(os.environ["STOCKCALC_AUDIT_LOG"], encoding="utf-8"))
for h in audit.handlers:
    h.setFormatter(logging.Formatter("%(asctime)s AUDIT %(message)s"))
audit.propagate = False

client = httpx.Client(base_url=BASE_URL, timeout=TIMEOUT)
mcp = MCPServer("stockcalc")
READ_ONLY = ToolAnnotations(readOnlyHint=True, idempotentHint=True, openWorldHint=True)

MATERIAL_RE = re.compile(r"\d{5,18}")
PLANT_RE = re.compile(r"[A-Za-z0-9]{1,4}")
QUERY_RE = re.compile(r"[A-Za-z0-9 ,.:/+\-]{2,60}")

MAX_LIST = 120          # maksimal 10 tahun data bulanan
MAX_KOMPONEN = 1000     # model Non Moving O(n^2) di backend
MAX_NUMBER = 1e13

NUM, LIST, SL_LIST, BOOL = "num", "list", "sl_list", "bool"
DEMAND_FIELDS = {"demand_list": LIST, "leadtime_list": LIST, "unit_price": NUM, "order_cost": NUM,
                 "percent_holding": NUM}
PROB_FIELDS = {**DEMAND_FIELDS, "std_tahunan": NUM, "stock_out_effect": NUM, "service_level": SL_LIST}
NONMOVING_FIELDS = {"unit_price": NUM, "jumlah_komponen_terpasang": NUM, "stock_out_effect": NUM}
MANUAL_FIELDS = {
    "deterministik": DEMAND_FIELDS,
    "normal": PROB_FIELDS,
    "poisson": PROB_FIELDS,
    "minmax": {**DEMAND_FIELDS, "initial_inventory": NUM, "service_level": SL_LIST, "ROQ_with_cost": BOOL},
    "regret": NONMOVING_FIELDS,
    "linear": NONMOVING_FIELDS,
    "nonlinear": NONMOVING_FIELDS,
}
OVERRIDE_FIELDS = ("lead_time", "lead_time_min", "lead_time_max", "lead_time_std", "unit_price",
                   "order_cost", "holding_cost", "stock_out_effect", "current_stock", "yearly_demand_rate",
                   "standar_deviasi", "mean_demand", "std_demand", "min_demand")

INFO_FIELDS = (
    "deskripsi", "kategori", "material_category", "unit_of_measurement", "stock_strategy",
    "status_kontrak", "current_stock", "unit_price", "lead_time", "lead_time_min", "lead_time_max",
    "lead_time_std", "yearly_demand_rate", "mean_demand", "std_demand", "ROP_SAP", "EOQ_SAP", "rop_sap", "eoq_sap",
)

_calls: deque[float] = deque()


def _round(x):
    if isinstance(x, float):
        return int(x) if x.is_integer() else float(f"{x:.4g}") if abs(x) < 1e4 else round(x, 1)
    if isinstance(x, dict):
        return {k: _round(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_round(v) for v in x]
    return x


def _out(data) -> str:
    return json.dumps(_round(data), ensure_ascii=False, separators=(",", ":"))


def _error_detail(r: httpx.Response) -> str:
    try:
        body = r.json()
    except ValueError:
        return "respons bukan JSON"
    if isinstance(body, dict) and isinstance(body.get("detail"), list):
        missing = [e["loc"][-1] for e in body["detail"] if e.get("type") == "missing"]
        if missing:
            return "parameter wajib belum diisi: " + ", ".join(map(str, missing))
        return "; ".join(f"{e['loc'][-1]}: {e['msg']}" for e in body["detail"])[:300]
    if isinstance(body, dict):
        return str(body.get("message") or body.get("detail") or body)[:300]
    return str(body)[:300]


def _call(method: str, path: str, **kwargs):
    try:
        r = client.request(method, path, **kwargs)
    except httpx.HTTPError as e:
        audit.warning("api_unreachable path=%s base=%s err=%s", path, BASE_URL, type(e).__name__)
        raise ToolError("API Stock Calculation tidak dapat dihubungi. Coba lagi nanti atau hubungi admin.")
    if r.status_code >= 400:
        audit.warning("api_error path=%s status=%s", path, r.status_code)
        if r.status_code in (401, 403):
            raise ToolError("Akses ke API Stock Calculation ditolak (kredensial). Hubungi admin; jangan diulang.")
        if r.status_code >= 500:
            raise ToolError(f"API {path} sedang bermasalah (HTTP {r.status_code}).")
        raise ToolError(f"API {path} HTTP {r.status_code}: {_error_detail(r)}")
    return r.json()


def _guard(tool: str, **meta):
    now = time.monotonic()
    while _calls and now - _calls[0] > 60:
        _calls.popleft()
    if len(_calls) >= RATE_LIMIT:
        audit.warning("rate_limited tool=%s %s", tool, meta)
        raise ToolError(f"Batas {RATE_LIMIT} panggilan tool per menit tercapai. Persempit permintaan "
                        "(analisa per material, bukan massal) dan coba lagi sebentar lagi.")
    _calls.append(now)
    audit.info("tool=%s %s", tool, " ".join(f"{k}={v}" for k, v in meta.items()))


def _check(material: str | None = None, plant: str | None = None):
    if material is not None and not MATERIAL_RE.fullmatch(material):
        raise ToolError("Kode material tidak valid. Gunakan angka saja, mis. '6000625'.")
    if plant is not None and not PLANT_RE.fullmatch(plant):
        raise ToolError("Kode plant tidak valid. Contoh: 'C601'.")


def _num(name: str, v, lo: float = 0, hi: float = MAX_NUMBER):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not lo <= v <= hi:
        raise ToolError(f"{name} harus angka {lo:g}..{hi:g}.")
    return v


def _validate_fields(params: dict, spec: dict, where: str):
    unknown = set(params) - set(spec)
    if unknown:
        raise ToolError(f"Field tidak dikenal untuk {where}: {', '.join(sorted(unknown))}. "
                        f"Field yang valid: {', '.join(spec)}.")
    for k, v in params.items():
        kind = spec[k]
        if kind == BOOL:
            if not isinstance(v, bool):
                raise ToolError(f"{k} harus true/false.")
        elif kind in (LIST, SL_LIST):
            if not isinstance(v, list) or not 1 <= len(v) <= (5 if kind == SL_LIST else MAX_LIST):
                raise ToolError(f"{k} harus list berisi 1..{5 if kind == SL_LIST else MAX_LIST} angka.")
            for x in v:
                _num(k, x, *((1, 99.9) if kind == SL_LIST else (0, MAX_NUMBER)))
        elif k == "jumlah_komponen_terpasang":
            _num(k, v, 1, MAX_KOMPONEN)
        elif k == "percent_holding":
            _num(k, v, 0, 100)
        else:
            _num(k, v)


def _last_12_complete_months(demand_data: dict, today: date | None = None) -> list[float]:
    today = today or date.today()
    flat = [
        v for y in sorted(demand_data, key=int) for m, v in enumerate(demand_data[y], start=1)
        if (int(y), m) < (today.year, today.month)
    ]
    last = flat[-12:]
    return [0.0] * (12 - len(last)) + last


def _temuan(info: dict, rec: dict, sim: dict | None, kosong: list[str]) -> list[str]:
    t = []
    if kosong:
        t.append(f"Data kosong diisi 0: {', '.join(kosong)}. Hasil kurang andal.")
    if (info.get("unit_price") or 0) <= 1:
        t.append(f"Unit price {info.get('unit_price')} tidak wajar; EOQ/TCO tidak bisa dipercaya.")
    stock = info.get("current_stock")
    if stock is not None and "ROP" in rec and stock <= rec["ROP"]:
        t.append(f"Stok sekarang ({stock:g}) <= ROP ({rec['ROP']:g}): perlu order.")
    if stock is not None and rec.get("max_stock") and stock > rec["max_stock"]:
        t.append(f"Stok sekarang ({stock:g}) > Max ({rec['max_stock']:g}): overstock.")
    if sim:
        inv = sim.get("Available Inventory", [])
        habis = [i + 1 for i, v in enumerate(inv) if v <= 0]
        if habis:
            t.append(f"Simulasi: stok habis/negatif di bulan ke-{habis[0]}.")
    if info.get("material_category") and rec.get("abc_indicator") and \
            info["material_category"] != rec["abc_indicator"]:
        t.append(f"ABC SAP {info['material_category']} berbeda dengan rekomendasi {rec['abc_indicator']}.")
    return t


def _load(material: str, plant: str, use_data_ta: bool, with_history: bool = True):
    fit = _call("POST", "/fit-data", json={
        "material_codes": [material], "plant": plant, "use_data_ta": use_data_ta})
    params = fit[0] if isinstance(fit, list) and fit else {}
    if not params.get("kategori"):
        raise ToolError("Material tidak ditemukan di plant tersebut.")
    history = {}
    if with_history and params["kategori"] != "Non Moving":
        history = _call("POST", "/history-monthly", json={
            "material": material, "plant": plant, "use_data_ta": use_data_ta})
    return params, (history.get("demand_data") or None), history.get("first_demand_date")


def _build_inp(params: dict, service_level, jumlah_komponen_terpasang, overrides: dict):
    inp = {k: (0 if v is None else v) for k, v in params.items()}
    inp.update(service_level=service_level, jumlah_komponen_terpasang=jumlah_komponen_terpasang)
    inp.update(overrides)
    if "unit_price" in overrides and "holding_cost" not in overrides:
        inp["holding_cost"] = inp["unit_price"] * HOLDING_PCT
    return inp


def _validate_common(material, plant, service_level, jumlah_komponen_terpasang, overrides):
    _check(material, plant)
    _num("service_level", service_level, 1, 99.9)
    _num("jumlah_komponen_terpasang", jumlah_komponen_terpasang, 1, MAX_KOMPONEN)
    overrides = overrides or {}
    _validate_fields(overrides, dict.fromkeys(OVERRIDE_FIELDS, NUM), "overrides")
    return overrides


def _complete_months(demand_data: dict, today: date | None = None) -> list[tuple[str, float]]:
    today = today or date.today()
    return [(f"{y}-{m:02d}", v) for y in sorted(demand_data, key=int)
            for m, v in enumerate(demand_data[y], start=1) if (int(y), m) < (today.year, today.month)]


@mcp.tool(annotations=READ_ONLY, structured_output=False)
def analyze_material(
    material: str,
    plant: str,
    use_data_ta: bool = True,
    service_level: float = 90,
    jumlah_komponen_terpasang: float = 5,
    overrides: dict | None = None,
) -> str:
    """Rekomendasi stok 1 material SAP dalam 1 panggilan: kategori pola & metode, parameter,
    rekomendasi (SS/ROP/EOQ/Max/TCO/ABC), demand tahunan, simulasi stok 12 bulan, dan temuan.
    Model dipilih otomatis dari kategori hasil klasifikasi.

    material: kode angka, mis. '6000625'. plant: kode plant, mis. 'C601'.
    service_level: persen (mis. 80). jumlah_komponen_terpasang: hanya untuk Non Moving.
    overrides: what-if 1 skenario, timpa parameter, mis. {"lead_time": 6, "unit_price": 150000}.
    Jika unit_price diubah, holding_cost dihitung ulang 5%. Untuk uji banyak parameter sekaligus
    pakai sensitivity_analysis. Field overrides yang valid: lead_time, lead_time_min, lead_time_max,
    lead_time_std, unit_price, order_cost, holding_cost, stock_out_effect, current_stock,
    yearly_demand_rate, standar_deviasi, mean_demand, std_demand, min_demand.
    """
    overrides = _validate_common(material, plant, service_level, jumlah_komponen_terpasang, overrides)
    _guard("analyze_material", material=material, plant=plant, ta=use_data_ta,
           overrides=",".join(sorted(overrides)) or "-")
    params, demand_data, first_demand = _load(material, plant, use_data_ta)
    kategori = params["kategori"]
    kosong = [k for k, v in params.items() if v is None and k not in overrides]
    inp = _build_inp(params, service_level, jumlah_komponen_terpasang, overrides)

    calc = _call("POST", "/calculate", json=[{
        "material": material, "kategori": kategori, "plant": plant,
        "input_parameter": inp, "demand_data": demand_data}])
    rec = calc[0] if calc else {}

    sim = None
    if "ROP" in rec and "EOQ" in rec:
        demand_12 = _last_12_complete_months(demand_data) if demand_data else [0.0] * 12
        raw = _call("POST", "/stock-monthly", json={
            "lead_time": inp.get("lead_time", 0),
            "initial_inventory": int(inp.get("current_stock", 0)),
            "ROP": rec["ROP"], "EOQ": rec["EOQ"],
            "safety_stock": rec.get("safety_stock", 0),
            "request_demand": [round(x) for x in demand_12],
        })
        sim = {k: raw[k] for k in ("Available Inventory", "Order Issue", "Order Entry") if k in raw}
        sim["Demand"] = demand_12

    info = {k: inp[k] for k in INFO_FIELDS if k in inp}
    info["service_level"] = service_level
    drop = {"material", "plant", "kategori"}
    result = {
        "material": material, "plant": plant, "info": info,
        "rekomendasi": [{k: v for k, v in r.items() if k not in drop} for r in calc],
    }
    if overrides:
        result["overrides"] = overrides
    if demand_data:
        result["demand_tahunan"] = {y: sum(demand_data[y]) for y in sorted(demand_data, key=int)}
        result["bulan_dengan_pengambilan"] = sum(1 for _, v in _complete_months(demand_data) if v > 0)
        result["first_demand_date"] = first_demand
    if sim:
        result["simulasi_12_bulan"] = sim
    result["temuan"] = _temuan(info, rec, sim, kosong)
    return _out(result)


HISTORY_FIELDS = ("deskripsi", "kategori", "unit_of_measurement", "current_stock", "unit_price",
                  "lead_time", "lead_time_min", "lead_time_max", "lead_time_std",
                  "yearly_demand_rate", "standar_deviasi", "mean_demand", "std_demand", "min_demand",
                  "ROP_SAP", "EOQ_SAP", "rop_sap", "eoq_sap")


@mcp.tool(annotations=READ_ONLY, structured_output=False)
def get_material_history(material: str, plant: str, use_data_ta: bool = True,
                         from_year: int | None = None) -> str:
    """Data historis 1 material: demand bulanan per tahun (sejak 2018) beserta statistiknya,
    ringkasan lead time PR->GR (rata-rata/min/max/std, bulan), harga satuan terakhir, stok saat ini,
    dan ROP/EOQ SAP. Pakai untuk pertanyaan tren/pola/riwayat; untuk rekomendasi pakai analyze_material.
    from_year opsional untuk membatasi tahun demand (mis. 2022).
    Catatan: API hanya menyediakan lead time agregat dan harga terakhir (bukan riwayat per PO/harga).
    """
    _check(material, plant)
    if from_year is not None:
        _num("from_year", from_year, 2000, 2100)
    _guard("get_material_history", material=material, plant=plant, ta=use_data_ta, from_year=from_year)
    params, demand_data, first_demand = _load(material, plant, use_data_ta)
    result = {"material": material, "plant": plant,
              "data": {k: params[k] for k in HISTORY_FIELDS if k in params}}
    if not demand_data:
        result["demand"] = "Tidak ada data demand (Non Moving atau belum ada pengambilan)."
        return _out(result)

    years = [y for y in sorted(demand_data, key=int) if from_year is None or int(y) >= from_year]
    months = [(k, v) for k, v in _complete_months(demand_data) if k[:4] in years]
    yearly = {y: sum(demand_data[y]) for y in years}
    full_years = [y for y in years if int(y) < date.today().year]
    stats = {
        "total_per_tahun": yearly,
        "bulan_lengkap": len(months),
        "bulan_dengan_pengambilan": sum(1 for _, v in months if v > 0),
        "rata_rata_bulanan": sum(v for _, v in months) / len(months) if months else 0,
    }
    if months:
        peak = max(months, key=lambda kv: kv[1])
        stats["bulan_puncak"] = {"bulan": peak[0], "jumlah": peak[1]}
    if len(full_years) >= 2:
        last, prev = full_years[-1], full_years[:-1]
        avg_prev = sum(yearly[y] for y in prev) / len(prev)
        stats[f"perubahan_{last}_vs_rata2_sebelumnya_pct"] = (
            (yearly[last] - avg_prev) / avg_prev * 100 if avg_prev else None)
    result["demand_bulanan"] = {y: demand_data[y] for y in years}
    result["statistik_demand"] = stats
    result["first_demand_date"] = first_demand
    if str(date.today().year) in years:
        result["catatan"] = f"Tahun {date.today().year} belum lengkap; statistik hanya memakai bulan yang sudah lewat."
    return _out(result)


# Parameter yang benar-benar dipakai tiap model di calculation.py (selain service_level).
SENSITIVITY_PARAMS = {
    "Deterministik": ("yearly_demand_rate", "unit_price", "order_cost", "lead_time"),
    "Normal": ("yearly_demand_rate", "standar_deviasi", "lead_time", "unit_price", "order_cost",
               "stock_out_effect", "service_level"),
    "Poisson": ("yearly_demand_rate", "lead_time", "unit_price", "order_cost", "stock_out_effect",
                "service_level"),
    "Tak Tentu": ("mean_demand", "std_demand", "yearly_demand_rate", "lead_time", "lead_time_max",
                  "lead_time_std", "unit_price", "order_cost", "service_level"),
    "Non Moving": ("unit_price", "stock_out_effect", "jumlah_komponen_terpasang"),
}
METRIC_NAMES = {"safety_stock": "SS", "ROP": "ROP", "EOQ": "EOQ", "max_stock": "Max",
                "total_cost_optimal": "TCO"}
NONMOVING_PREFIX = {"Minimasi Regret": "regret", "Probabilistik Kerusakan Linear": "linear",
                    "Probabilistik Kerusakan Nonlinear": "nonlinear"}


def _metrics(rows: list[dict]) -> dict:
    out = {}
    for r in rows:
        prefix = NONMOVING_PREFIX.get(r.get("metode"), "") if len(rows) > 1 else ""
        for k, name in METRIC_NAMES.items():
            if isinstance(r.get(k), (int, float)):
                out[f"{prefix}_{name}" if prefix else name] = r[k]
    return out


def _pct(new, base):
    return None if not base else (new - base) / abs(base) * 100


@mcp.tool(annotations=READ_ONLY, structured_output=False)
def sensitivity_analysis(
    material: str,
    plant: str,
    use_data_ta: bool = True,
    service_level: float = 90,
    jumlah_komponen_terpasang: float = 5,
    persen: float = 20,
    overrides: dict | None = None,
) -> str:
    """Analisa sensitivitas otomatis 1 material: setiap parameter yang dipakai model material ini
    diubah -persen dan +persen (default 20%), lalu dihitung ulang SS/ROP/EOQ/Max/TCO oleh backend
    dalam 1 request. Hasil diurutkan dari parameter paling berpengaruh (dampak_maks_pct, tanpa TCO).
    overrides opsional untuk mengganti baseline (field sama dengan analyze_material).
    holding_cost selalu mengikuti 5% x unit_price. Parameter bernilai 0 dilewati.
    """
    overrides = _validate_common(material, plant, service_level, jumlah_komponen_terpasang, overrides)
    _num("persen", persen, 1, 50)
    _guard("sensitivity_analysis", material=material, plant=plant, ta=use_data_ta, persen=persen,
           overrides=",".join(sorted(overrides)) or "-")
    params, _, _ = _load(material, plant, use_data_ta, with_history=False)
    kategori = params["kategori"]
    if kategori not in SENSITIVITY_PARAMS:
        raise ToolError(f"Kategori {kategori} belum didukung analisa sensitivitas.")
    base = _build_inp(params, service_level, jumlah_komponen_terpasang, overrides)
    base["holding_cost"] = base.get("unit_price", 0) * HOLDING_PCT

    bounds = {"service_level": (1, 99.9), "jumlah_komponen_terpasang": (1, MAX_KOMPONEN)}
    scenarios, tested, skipped = [base], [], []
    for p in SENSITIVITY_PARAMS[kategori]:
        v = base.get(p) or 0
        if not v:
            skipped.append(p)
            continue
        lo, hi = bounds.get(p, (0, MAX_NUMBER))
        values = [min(max(v * (1 + s * persen / 100), lo), hi) for s in (-1, 1)]
        if p == "jumlah_komponen_terpasang":
            values = [max(1, round(x)) for x in values]
        for x in values:
            inp = {**base, p: x}
            if p == "unit_price":
                inp["holding_cost"] = x * HOLDING_PCT
            scenarios.append(inp)
        tested.append((p, v, values))

    calc = _call("POST", "/calculate", json=[
        {"material": material, "kategori": kategori, "plant": plant, "input_parameter": inp}
        for inp in scenarios])
    per = 3 if kategori == "Non Moving" else 1
    if len(calc) != len(scenarios) * per:
        raise ToolError("Jumlah hasil dari API tidak sesuai jumlah skenario.")
    results = [_metrics(calc[i * per:(i + 1) * per]) for i in range(len(scenarios))]
    baseline = results[0]

    rows = []
    for i, (p, v, values) in enumerate(tested):
        lo_r, hi_r = results[1 + 2 * i], results[2 + 2 * i]
        row = {"parameter": p, "nilai": [values[0], v, values[1]]}
        dampak = 0.0
        for m, b in baseline.items():
            trio = [lo_r.get(m), b, hi_r.get(m)]
            if trio[0] != b or trio[2] != b:
                row[m] = trio
            if not m.endswith("TCO"):
                for r in (lo_r, hi_r):
                    d = _pct(r.get(m, b), b)
                    if d is not None:
                        dampak = max(dampak, abs(d))
        row["dampak_maks_pct"] = dampak
        rows.append(row)
    rows.sort(key=lambda r: r["dampak_maks_pct"], reverse=True)

    result = {"material": material, "plant": plant, "kategori": kategori,
              "metode": calc[0].get("metode") if per == 1 else list(NONMOVING_PREFIX),
              "persen": persen, "baseline": baseline,
              "format": "tiap metrik = [hasil -persen, baseline, hasil +persen]; metrik yang tidak berubah tidak ditampilkan",
              "sensitivitas": rows}
    if skipped:
        result["dilewati_nilai_0"] = skipped
    if overrides:
        result["overrides"] = overrides
    return _out(result)


MANUAL_ENDPOINTS = {
    "deterministik": "/deterministik-manual",
    "normal": "/normal-manual",
    "poisson": "/poisson-manual",
    "minmax": "/manual-input",
    "regret": "/regret-manual",
    "linear": "/linear-manual",
    "nonlinear": "/nonlinear-manual",
}


@mcp.tool(annotations=READ_ONLY, structured_output=False)
def calculate_manual(
    model: Literal["deterministik", "normal", "poisson", "minmax", "regret", "linear", "nonlinear"],
    params: dict,
) -> str:
    """Hitung stok dengan parameter manual (tanpa kode material SAP), untuk what-if/validasi.

    Field params per model (demand_list per bulan, leadtime_list dalam bulan, persen dalam angka 0-100):
    - deterministik: demand_list, leadtime_list, unit_price, order_cost, percent_holding
    - normal/poisson: field deterministik + std_tahunan, stock_out_effect, service_level (list, mis. [90,95])
    - minmax: demand_list, leadtime_list, unit_price, initial_inventory, percent_holding,
      service_level (list), order_cost, ROQ_with_cost (bool)
    - regret/linear/nonlinear (tanpa demand): unit_price, jumlah_komponen_terpasang, stock_out_effect
    Default: order_cost 500000, percent_holding 5, stock_out_effect 3730000000.
    Batas: list maks 120 angka, service_level 1..99.9 (maks 5 nilai), jumlah_komponen_terpasang 1..1000.
    """
    _validate_fields(params, MANUAL_FIELDS[model], f"model {model}")
    _guard("calculate_manual", model=model)
    return _out(_call("POST", MANUAL_ENDPOINTS[model], json=params))


@mcp.tool(annotations=READ_ONLY, structured_output=False)
def benefit_cost_ratio(
    material: str,
    plant: str,
    unit_price: float,
    suku_bunga: float,
    sisa_tahun_pemakaian: int,
    stock_out_effect: float = 3_730_000_000,
) -> str:
    """BCR: perlu tidaknya penyediaan sparepart berdasarkan sisa umur pakai (tahun).
    suku_bunga desimal (0.05 = 5%). BCR > 1 berarti perlu penyediaan stok."""
    _check(material, plant)
    _num("unit_price", unit_price)
    _num("suku_bunga", suku_bunga, 0, 1)
    _num("sisa_tahun_pemakaian", sisa_tahun_pemakaian, 1, 100)
    _num("stock_out_effect", stock_out_effect)
    _guard("benefit_cost_ratio", material=material, plant=plant)
    res = _call("POST", "/calculate", json=[{
        "material": material, "plant": plant, "kategori": "Benefit Cost Ratio",
        "input_parameter": {"unit_price": unit_price, "suku_bunga": suku_bunga,
                            "sisa_tahun_pemakaian": sisa_tahun_pemakaian,
                            "stock_out_effect": stock_out_effect}}])
    r = res[0]
    return _out({"bcr": r["bcr"], "perlu_penyediaan_stock": r["perlu_penyediaan_stock"]})


@mcp.tool(annotations=READ_ONLY, structured_output=False)
def search_material(query: str, plant: str | None = None, limit: int = 25) -> str:
    """Cari material berdasarkan kode atau potongan deskripsi (mis. 'BEARING').
    plant opsional (mis. 'C601'). Hasil: total dan items [kode, plant, deskripsi].
    Jika total > jumlah items, persempit query (jangan ulang dengan limit lebih besar)."""
    if not QUERY_RE.fullmatch(query):
        raise ToolError("Query pencarian tidak valid (2-60 karakter: huruf, angka, spasi, , . : / + -).")
    if "--" in query:
        raise ToolError("Query pencarian tidak boleh mengandung '--'.")
    _check(plant=plant)
    limit = max(1, min(limit, 50))
    _guard("search_material", query=query, plant=plant or "-", limit=limit)
    data = _call("GET", "/master-material", params={"material": query, "plant": plant})
    items = [[d["MATERIAL"], d["PLANT"], d["DESCRIPTION"]] for d in data[:limit]]
    return _out({"total": len(data), "items": items})


def http_app():
    import hmac

    from mcp.server.transport_security import TransportSecuritySettings
    from starlette.responses import JSONResponse, PlainTextResponse

    token = os.getenv("STOCKCALC_MCP_TOKEN", "")
    if len(token) < 32:
        raise SystemExit("STOCKCALC_MCP_TOKEN wajib diisi (minimal 32 karakter) untuk mode HTTP.")
    hosts = [h.strip() for h in os.getenv("STOCKCALC_ALLOWED_HOSTS", "").split(",") if h.strip()]
    security = TransportSecuritySettings(enable_dns_rebinding_protection=bool(hosts),
                                         allowed_hosts=hosts, allowed_origins=[])
    app = mcp.streamable_http_app(stateless_http=True, json_response=True, transport_security=security,
                                  host="0.0.0.0")
    expected = f"Bearer {token}".encode()

    async def asgi(scope, receive, send):
        if scope["type"] == "http":
            if scope["path"] == "/health":
                return await PlainTextResponse("ok")(scope, receive, send)
            auth = dict(scope["headers"]).get(b"authorization", b"")
            if not hmac.compare_digest(auth, expected):
                client_ip = (scope.get("client") or ("?",))[0]
                audit.warning("auth_failed ip=%s path=%s", client_ip, scope["path"])
                return await JSONResponse({"error": "unauthorized"}, 401,
                                          {"WWW-Authenticate": "Bearer"})(scope, receive, send)
        await app(scope, receive, send)

    return asgi


if __name__ == "__main__":
    if os.getenv("STOCKCALC_TRANSPORT", "stdio") == "http":
        import uvicorn

        uvicorn.run(http_app(), host="0.0.0.0", port=int(os.getenv("PORT", "8000")),
                    proxy_headers=True, forwarded_allow_ips="*")
    else:
        mcp.run()
