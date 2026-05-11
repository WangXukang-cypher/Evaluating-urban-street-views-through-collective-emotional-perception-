from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List

from emotion_vlm.utils import ensure_dir


def write_metrics_markdown(path: str | Path, sections: Dict[str, Dict[str, float]]) -> None:
    target = Path(path)
    ensure_dir(target.parent)
    lines: List[str] = []
    for title, metrics in sections.items():
        lines.append(f"## {title}")
        lines.append("")
        for key, value in metrics.items():
            lines.append(f"- {key}: {value:.6f}" if isinstance(value, float) else f"- {key}: {value}")
        lines.append("")
    target.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")
