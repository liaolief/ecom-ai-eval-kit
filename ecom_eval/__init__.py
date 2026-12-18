"""Support python -m ecom_eval.eval_runner directly from a source checkout."""
from pathlib import Path

__path__.append(str(Path(__file__).resolve().parents[1] / "src" / "ecom_eval"))
