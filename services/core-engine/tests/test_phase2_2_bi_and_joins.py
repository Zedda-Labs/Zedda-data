import pytest

from helpers import approve_suggested_types, isolated_app_client


@pytest.fixture()
def isolated_client(monkeypatch):
    with isolated_app_client(monkeypatch, prefix="autosage_p22_") as (client, _, _, _):
        yield client


def test_bi_query_slicing_multi_table_join_and_dashboard_persistence(isolated_client):
    client = isolated_client

    proj = client.post("/api/v1/projects", json={"name": "Sales BI Project"}).json()
    project_id = proj["id"]

    orders_csv = (
        "order_id,customer_id,region,amount,units\n"
        "101,1,North,120.5,2\n"
        "102,2,South,80.0,1\n"
        "103,1,North,200.0,4\n"
        "104,3,West,150.0,3\n"
        "105,2,South,60.0,1\n"
    ).encode("utf-8")

    customers_csv = (
        "cust_id,segment,country\n"
        "1,Enterprise,US\n"
        "2,SMB,CA\n"
        "4,Enterprise,UK\n"
    ).encode("utf-8")

    up1 = client.post(
        "/api/v1/datasets/upload",
        data={"project_id": project_id},
        files={"file": ("orders.csv", orders_csv, "text/csv")},
    )
    assert up1.status_code == 200, up1.text
    orders_id = approve_suggested_types(client, up1.json()["id"])

    up2 = client.post(
        "/api/v1/datasets/upload",
        data={"project_id": project_id},
        files={"file": ("customers.csv", customers_csv, "text/csv")},
    )
    assert up2.status_code == 200, up2.text
    customers_id = approve_suggested_types(client, up2.json()["id"])

    # 1. DuckDB BI group-by query with filter
    bi_res = client.post(
        f"/api/v1/datasets/{orders_id}/bi-query",
        json={
            "group_by": ["region"],
            "aggregations": [{"column": "amount", "func": "sum", "alias": "total_sales"}],
            "filters": [{"column": "amount", "op": "gte", "value": 80}],
            "order_by": "total_sales",
            "order_dir": "desc",
            "limit": 10,
        },
    )
    assert bi_res.status_code == 200, bi_res.text
    bi_data = bi_res.json()
    assert bi_data["filteredRows"] == 4
    assert bi_data["rows"][0]["region"] == "North"
    assert round(bi_data["rows"][0]["total_sales"], 2) == 320.5

    # Reject unknown column cleanly (SQL injection guard)
    bad_bi = client.post(
        f"/api/v1/datasets/{orders_id}/bi-query",
        json={
            "group_by": ["nonexistent; DROP TABLE orders;"],
            "aggregations": [],
            "filters": [],
        },
    )
    assert bad_bi.status_code == 400

    # 2. Inner join orders + customers on customer_id = cust_id
    join_inner = client.post(
        f"/api/v1/projects/{project_id}/datasets/join",
        json={
            "left_dataset_id": orders_id,
            "right_dataset_id": customers_id,
            "left_key": "customer_id",
            "right_key": "cust_id",
            "join_type": "inner",
            "output_name": "orders_enriched",
        },
    )
    assert join_inner.status_code == 200, join_inner.text
    joined = join_inner.json()
    assert joined["dataset"]["row_count"] == 4  # customer_id 3 has no customer match
    assert joined["dataset"]["col_count"] == 7  # 5 + 3 - 1 coalesced key
    joined_id = joined["dataset"]["id"]

    # Query aggregated spend by customer segment on joined dataset
    seg_bi = client.post(
        f"/api/v1/datasets/{joined_id}/bi-query",
        json={
            "group_by": ["segment"],
            "aggregations": [{"column": "amount", "func": "sum", "alias": "seg_sales"}],
            "filters": [],
            "order_by": "seg_sales",
            "order_dir": "desc",
        },
    )
    assert seg_bi.status_code == 200, seg_bi.text
    seg_rows = {r["segment"]: r["seg_sales"] for r in seg_bi.json()["rows"]}
    assert round(seg_rows["Enterprise"], 2) == 320.5
    assert round(seg_rows["SMB"], 2) == 140.0

    # 3. Save, list, update, delete BI Dashboard
    save_res = client.post(
        f"/api/v1/projects/{project_id}/dashboards",
        json={
            "name": "Revenue Executive Board",
            "layout": {
                "accentColor": "teal",
                "widgets": [
                    {"id": "w1", "title": "Sales by Segment", "type": "bar", "dimension": "segment", "measure": "amount", "agg": "sum"}
                ],
            },
        },
    )
    assert save_res.status_code == 200, save_res.text
    dash_id = save_res.json()["id"]

    list_res = client.get(f"/api/v1/projects/{project_id}/dashboards")
    assert list_res.status_code == 200
    assert len(list_res.json()) == 1
    assert list_res.json()[0]["name"] == "Revenue Executive Board"

    legacy_layout = list_res.json()[0]["layout"]
    first_page = [{**legacy_layout["widgets"][0], "width": 8, "height": 340}]
    pages = [
        {"id": "overview", "name": "Overview", "widgets": first_page},
        {"id": "details", "name": "Details", "widgets": []},
    ]
    updated_layout = {**legacy_layout, "widgets": first_page, "pages": pages}
    update = client.post(
        f"/api/v1/projects/{project_id}/dashboards",
        json={"id": dash_id, "name": "Revenue Executive Board", "layout": updated_layout},
    )
    assert update.status_code == 200, update.text
    dashboards = client.get(f"/api/v1/projects/{project_id}/dashboards").json()
    assert len(dashboards) == 1
    assert dashboards[0]["id"] == dash_id
    assert dashboards[0]["layout"] == updated_layout

    del_res = client.delete(f"/api/v1/dashboards/{dash_id}")
    assert del_res.status_code == 200
    assert len(client.get(f"/api/v1/projects/{project_id}/dashboards").json()) == 0
