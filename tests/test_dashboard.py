import json
import re
from pathlib import Path

from llm_gate.config import parse_config
from llm_gate.telemetry import Metrics

DASHBOARD = Path(__file__).parents[1] / "dashboards" / "llm-gate.json"


def _exported_names() -> set[str]:
    metrics = Metrics(
        parse_config(
            {
                "providers": {"p": {"base_url": "http://p.test/v1"}},
                "routes": [{"model": "m", "provider": "p"}],
            }
        )
    )
    names = set()
    for family in metrics.registry.collect():
        if family.type == "counter":
            names.add(f"{family.name}_total")
        else:
            names.update(f"{family.name}_{suffix}" for suffix in ("bucket", "count", "sum"))
    return names


def test_dashboard_queries_only_exported_metrics_through_the_datasource_variable() -> None:
    dashboard = json.loads(DASHBOARD.read_text())
    names = _exported_names()
    for panel in dashboard["panels"]:
        assert panel["datasource"]["uid"] == "${datasource}"
        for target in panel["targets"]:
            used = set(re.findall(r"\b([a-z_]+)\{", target["expr"]))
            assert used and used <= names, target["expr"]
