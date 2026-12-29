import io
import json
import openpyxl
import polars as pl
import pytest

from helpers import isolated_app_client, wait_for_training_run
from services import data_service


@pytest.fixture()
def isolated_client(monkeypatch):
    with isolated_app_client(monkeypatch, prefix="autosage_f1f3_") as (client, _, _, _):
        yield client


def test_f1_f2_f3_csv_raw_values_mixed_dates_late_text_and_lossy_utf8():
    # F1 + F2: leading zeros, phone numbers, mixed date formats
    raw_csv = b"phone,zip,date\n09876543210,00123,2026-01-05\n01234567890,00456,05/01/2026\n"
    df = data_service.load_to_polars(raw_csv, "clients.csv")
    assert df["phone"].dtype in (pl.Utf8, pl.String)
    assert df["zip"].dtype in (pl.Utf8, pl.String)
    assert df["phone"].to_list() == ["09876543210", "01234567890"]
    assert df["zip"].to_list() == ["00123", "00456"]
    assert df["date"].to_list() == ["2026-01-05", "05/01/2026"]

    # utf8-lossy fallback must also keep infer_schema=False semantics
    lossy_csv = b"phone,zip,note,val\n09876543210,00123,caf\xff,10\n00007,00999,ok,abc\n"
    df_lossy = data_service.load_to_polars(lossy_csv, "lossy.csv")
    assert df_lossy["phone"].to_list() == ["09876543210", "00007"]
    assert df_lossy["zip"].to_list() == ["00123", "00999"]
    assert df_lossy["val"].to_list() == ["10", "abc"]

    # F3: 20,000 numbers followed by 'abc' must upload without parse crash
    late_text_csv = ("score\n" + "".join(f"{i}\n" for i in range(20000)) + "abc\n").encode("utf-8")
    df_late = data_service.load_to_polars(late_text_csv, "late_text.csv")
    assert len(df_late) == 20001
    assert df_late["score"].dtype in (pl.Utf8, pl.String)
    assert df_late["score"].tail(2).to_list() == ["19999", "abc"]


def test_f1_f3_excel_and_json_preserve_raw_values_and_mixed_types():
    # JSON array with >200 integers followed by 'abc' (exceeds Polars default infer_schema_length=100)
    json_records = [
        {"phone": "09876543210", "zip": "00123", "date": "2026-01-05", "val": i}
        for i in range(250)
    ]
    json_records.append({"phone": "00001", "zip": "00999", "date": "05/01/2026", "val": "abc"})
    df_json = data_service.load_to_polars(json.dumps(json_records).encode("utf-8"), "late.json")
    assert len(df_json) == 251
    assert df_json["phone"][0] == "09876543210"
    assert df_json["zip"][0] == "00123"
    assert str(df_json["val"][-1]) == "abc"

    # JSONL (.jsonl) with leading zeros, mixed dates, and late text
    jsonl_lines = [
        json.dumps({"phone": "09876543210", "zip": "00123", "date": "2026-01-05", "val": i})
        for i in range(150)
    ] + [json.dumps({"phone": "00042", "zip": "00007", "date": "05/01/2026", "val": "abc"})]
    df_jsonl = data_service.load_to_polars("\n".join(jsonl_lines).encode("utf-8"), "records.jsonl")
    assert len(df_jsonl) == 151
    assert df_jsonl["phone"][0] == "09876543210"
    assert df_jsonl["zip"][0] == "00123"
    assert str(df_jsonl["val"][-1]) == "abc"

    # Excel (.xlsx) with leading-zero text, zero-padded number format (123 as '00000'),
    # Excel datetime cell mixed with '05/01/2026', and 2,000+ numeric cells then 'abc'
    from datetime import datetime as _dt

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(["phone", "zip", "date", "val"])
    for i in range(2000):
        r_idx = i + 2
        ws.cell(row=r_idx, column=1, value="09876543210" if i % 2 == 0 else "01234567890")
        if i == 1:
            c_zip = ws.cell(row=r_idx, column=2, value=123)
            c_zip.number_format = "00000"
        else:
            c_zip = ws.cell(row=r_idx, column=2, value="00123")
            c_zip.number_format = "@"
        ws.cell(row=r_idx, column=3, value=_dt(2026, 1, 5) if i % 2 == 0 else "05/01/2026")
        ws.cell(row=r_idx, column=4, value=i)
    ws.cell(row=2002, column=1, value="00009")
    ws.cell(row=2002, column=2, value="00999")
    ws.cell(row=2002, column=3, value="05/01/2026")
    ws.cell(row=2002, column=4, value="abc")
    bio = io.BytesIO()
    wb.save(bio)

    df_xlsx = data_service.load_to_polars(bio.getvalue(), "clients.xlsx")
    assert len(df_xlsx) == 2001
    assert str(df_xlsx["phone"][0]) == "09876543210"
    assert str(df_xlsx["zip"][0]) == "00123"
    assert str(df_xlsx["zip"][1]) == "00123"
    assert "05/01/2026" in df_xlsx["date"].to_list()
    assert str(df_xlsx["val"][-1]) == "abc"


def test_f1_f3_api_suggestions_require_approval_never_guess_dates_or_null_bad_values(isolated_client):
    client = isolated_client
    proj_id = client.post("/api/v1/projects", json={"name": "F1F3 Strict Types"}).json()["id"]

    csv_bytes = (
        "phone,zip,order_date,amount,bad_num\n"
        "09876543210,00123,05/01/2026,100.5,10\n"
        "01234567890,00456,06/01/2026,200.25,20\n"
        "00007777777,00789,07/01/2026,300.75,30\n"
        "00008888888,00999,08/01/2026,400.00,40\n"
        "00009999999,00111,09/01/2026,500.50,abc\n"
    ).encode("utf-8")

    up = client.post(
        "/api/v1/datasets/upload",
        data={"project_id": proj_id},
        files={"file": ("raw_data.csv", csv_bytes, "text/csv")},
    )
    assert up.status_code == 200, up.text
    ds_id = up.json()["id"]

    # Raw preview must keep leading zeros and unparsed ambiguous dates untouched
    prev = client.get(f"/api/v1/datasets/{ds_id}/preview").json()
    assert prev["rows"][0]["phone"] == "09876543210"
    assert prev["rows"][0]["zip"] == "00123"
    assert prev["rows"][0]["order_date"] == "05/01/2026"

    # Profile computes suggestions without mutating raw data or guessing ambiguous DD/MM vs MM/DD
    prof_res = client.post(f"/api/v1/datasets/{ds_id}/profile")
    assert prof_res.status_code == 200, prof_res.text
    prof = prof_res.json()
    cols_by_name = {c["name"]: c for c in prof["columns"]}
    assert cols_by_name["phone"]["dtype"] in ("String", "Utf8")
    assert cols_by_name["zip"]["dtype"] in ("String", "Utf8")

    suggestions = {s["column"]: s for s in prof.get("suggestedTypeConversions", [])}
    # Leading-zero columns must NOT be suggested for silent integer conversion
    assert "phone" not in suggestions or suggestions["phone"]["suggestedType"] == "string"
    assert "zip" not in suggestions or suggestions["zip"]["suggestedType"] == "string"
    # Clean numeric string column should be suggested as float
    assert suggestions["amount"]["suggestedType"] == "float"
    assert suggestions["amount"]["invalidCount"] == 0
    # Ambiguous date column (05/01/2026..07/01/2026) must flag ambiguity & NOT guess day/month order
    assert suggestions["order_date"]["suggestedType"] == "datetime"
    assert suggestions["order_date"]["ambiguousDateOrder"] is True
    assert suggestions["order_date"]["suggestedFormat"] is None
    # Column with 2 numbers + 'abc' must report invalidCount=1 and sample ['abc']
    assert suggestions["bad_num"]["invalidCount"] == 1
    assert "abc" in suggestions["bad_num"]["invalidSamples"]

    # Trying to approve ambiguous datetime WITHOUT explicit date_format must fail (never guess!)
    r_guess = client.post(
        f"/api/v1/datasets/{ds_id}/approve-types",
        json={"conversions": [{"column": "order_date", "target_type": "datetime"}]},
    )
    assert r_guess.status_code == 422

    # Trying to convert bad_num to int with default on_error='fail' must fail (never silently turn 'abc' into null!)
    r_bad_num = client.post(
        f"/api/v1/datasets/{ds_id}/approve-types",
        json={"conversions": [{"column": "bad_num", "target_type": "integer"}]},
    )
    assert r_bad_num.status_code == 422
    assert "abc" in r_bad_num.text

    # Approving valid conversions with EXPLICIT DD/MM/YYYY format converts exact day/month & keeps phone/zip untouched
    r_ok = client.post(
        f"/api/v1/datasets/{ds_id}/approve-types",
        json={
            "conversions": [
                {"column": "amount", "target_type": "float"},
                {"column": "order_date", "target_type": "datetime", "date_format": "%d/%m/%Y"},
            ]
        },
    )
    assert r_ok.status_code == 200, r_ok.text
    typed = r_ok.json()
    typed_id = typed["dataset_id"]
    typed_cols = {c["name"]: c for c in typed["profile"]["columns"]}
    assert typed_cols["amount"]["type"] == "float"
    assert typed_cols["amount"]["mean"] == pytest.approx(300.4)
    assert typed_cols["order_date"]["type"] == "datetime"
    # 05/01/2026..09/01/2026 under %d/%m/%Y is January 5..9, NOT May..September!
    assert typed_cols["order_date"]["minDate"].startswith("2026-01-05")
    assert typed_cols["order_date"]["maxDate"].startswith("2026-01-09")

    typed_prev = client.get(f"/api/v1/datasets/{typed_id}/preview").json()
    assert typed_prev["rows"][0]["phone"] == "09876543210"
    assert typed_prev["rows"][0]["zip"] == "00123"


def test_f1_f3_numeric_profiling_and_training_work_after_approved_conversion(isolated_client):
    client = isolated_client
    proj_id = client.post("/api/v1/projects", json={"name": "F1F3 Train After Approval"}).json()["id"]

    lines = ["id_code,age,income,label"]
    for i in range(40):
        id_code = f"{i:05d}"
        age = 20 + (i % 30)
        income = 30000.0 + i * 1500.0
        label = 1 if income > 60000 else 0
        lines.append(f"{id_code},{age},{income:.1f},{label}")

    up = client.post(
        "/api/v1/datasets/upload",
        data={"project_id": proj_id},
        files={"file": ("train_raw.csv", "\n".join(lines).encode("utf-8"), "text/csv")},
    )
    assert up.status_code == 200, up.text
    raw_id = up.json()["id"]

    # Before approval: id_code keeps leading zeros, numeric columns stay raw text without stats
    prof_raw = client.post(f"/api/v1/datasets/{raw_id}/profile").json()
    raw_cols = {c["name"]: c for c in prof_raw["columns"]}
    assert "min" not in raw_cols["age"]
    assert "min" not in raw_cols["income"]

    # Approve age (int), income (float), label (int); leave id_code as text
    app_res = client.post(
        f"/api/v1/datasets/{raw_id}/approve-types",
        json={
            "conversions": [
                {"column": "age", "target_type": "integer"},
                {"column": "income", "target_type": "float"},
                {"column": "label", "target_type": "integer"},
            ]
        },
    )
    assert app_res.status_code == 200, app_res.text
    typed_id = app_res.json()["dataset_id"]
    typed_prof = app_res.json()["profile"]
    typed_cols = {c["name"]: c for c in typed_prof["columns"]}
    assert typed_cols["age"]["type"] == "integer"
    assert typed_cols["income"]["type"] == "float"
    assert "histogram" in typed_cols["income"]
    assert len(typed_prof["correlations"]) >= 1

    # Train AutoML on approved numeric dataset
    train_res = client.post(
        f"/api/v1/training/{proj_id}/run",
        json={
            "dataset_id": typed_id,
            "target_column": "label",
            "problem_type": "classification",
            "feature_columns": ["age", "income"],
            "test_size": 0.2,
            "cv_folds": 3,
            "include_neural_network": False,
        },
    )
    assert train_res.status_code in (200, 202), train_res.text
    run = wait_for_training_run(client, train_res.json()["id"])
    assert run["status"] == "completed", run
