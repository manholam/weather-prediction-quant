"""The static Pages build: the page in ``site/`` with the committed figures beside it.

``python -m weather_pm_quant.reporting.site [dir]`` writes it to ``dir`` (default ``build/site``).
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def build_pages(out: Path = ROOT / "build" / "site", root: Path = ROOT) -> Path:
    """Copy the page and ``reports/figures`` into ``out`` (the Pages artifact)."""
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(root / "site", out)
    shutil.copytree(root / "reports" / "figures", out / "figures")
    (out / ".nojekyll").write_text("")
    return out


def main(argv: list[str] | None = None) -> None:
    args = sys.argv[1:] if argv is None else argv
    out = Path(args[0]) if args else ROOT / "build" / "site"
    print(f"built {build_pages(out)}")


if __name__ == "__main__":
    main()
