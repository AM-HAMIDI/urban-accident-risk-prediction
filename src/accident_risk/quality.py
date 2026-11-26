"""Records every verification / cleaning rule with the number of rows it affected."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

from .common import LOG, iso, utcnow, write_json


@dataclass
class Rule:
    rule: str
    action: str           # dropped | nulled | flagged | imputed | fixed | info | check
    rows: int
    detail: str = ""


@dataclass
class QualityLog:
    source: str
    rows_in: int = 0
    rows_out: int = 0
    rules: list[Rule] = field(default_factory=list)
    stats: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def add(self, rule: str, action: str, rows: int, detail: str = "") -> None:
        rows = int(rows)
        self.rules.append(Rule(rule, action, rows, detail))
        if rows:
            LOG.info("%s: %-38s %-8s %9d %s", self.source, rule, action, rows, detail)

    def warn(self, msg: str) -> None:
        self.warnings.append(msg)
        LOG.warning("%s: %s", self.source, msg)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["generated_at"] = iso(utcnow())
        return d


def write_reports(logs: list[QualityLog], out_dir: Path) -> None:
    """quality_report.json (machine) + quality_report.md (human)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {"generated_at": iso(utcnow()), "sources": {q.source: q.to_dict() for q in logs}}
    existing = out_dir / "quality_report.json"
    if existing.exists():  # keep sections of sources not re-cleaned in this run
        import json
        old = json.loads(existing.read_text()).get("sources", {})
        payload["sources"] = {**old, **payload["sources"]}
    write_json(existing, payload)

    lines = ["# Data quality report", "", f"Generated {payload['generated_at']}", ""]
    for name, q in payload["sources"].items():
        lines += [f"## {name}", "", f"Rows in: **{q['rows_in']:,}** -> rows out: **{q['rows_out']:,}**", ""]
        lines += ["| Rule | Action | Rows | Detail |", "|---|---|---:|---|"]
        for r in q["rules"]:
            lines.append(f"| {r['rule']} | {r['action']} | {r['rows']:,} | {r['detail']} |")
        if q["stats"]:
            lines += ["", "**Statistics**", ""]
            lines += [f"- {k}: {v}" for k, v in q["stats"].items()]
        if q["warnings"]:
            lines += ["", "**Warnings**", ""] + [f"- {w}" for w in q["warnings"]]
        lines.append("")
    (out_dir / "quality_report.md").write_text("\n".join(lines))
