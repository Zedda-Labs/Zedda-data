from datetime import date

import polars as pl

from services.bi_service import execute_bi_query


def test_chronological_groups_are_ordered_before_the_limit():
    frame = pl.DataFrame({
        "order.date": [date(2025, 10, 1), date(2025, 2, 1), None, date(2025, 1, 1)],
        "amount": [500, 100, 900, 50],
    })
    query = {
        "group_by": ["order.date"],
        "aggregations": [{"column": "amount", "func": "sum", "alias": "total"}],
        "order_by": "order.date",
        "order_dir": "asc",
        "limit": 2,
        "preserve_null_groups": True,
    }
    assert execute_bi_query(frame, query)["rows"] == [
        {"order.date": "2025-01-01", "total": 50},
        {"order.date": "2025-02-01", "total": 100},
    ]
    query.update(order_dir="desc", limit=4)
    assert [row["order.date"] for row in execute_bi_query(frame, query)["rows"]] == [
        "2025-10-01", "2025-02-01", "2025-01-01", None,
    ]


def test_date_text_is_sorted_by_time_and_multi_selection_preserves_nulls():
    frame = pl.DataFrame({
        "when": ["2025-02-01T10:00:00+03:00", "2025-02-01T08:00:00Z", "2025-01-01T00:00:00Z"],
        "region": [None, "East", "West"],
        "segment": ["Direct", "Direct", "Partner"],
    })
    query = {
        "group_by": ["when"],
        "filters": [
            {"column": "region", "op": "in", "value": ["East", None, "West"]},
            {"column": "segment", "op": "eq", "value": "Direct"},
        ],
        "order_by": "when",
        "order_dir": "asc",
        "order_as_datetime": True,
    }
    result = execute_bi_query(frame, query)
    assert result["filteredRows"] == 2
    assert [row["when"] for row in result["rows"]] == [
        "2025-02-01T10:00:00+03:00", "2025-02-01T08:00:00Z",
    ]
