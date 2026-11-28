"""llm-decision-eval: measure whether a prompt change made an LLM's decisions better, not just different."""

from .checks import from_config, run_checks
from .dataset import Example, load, stratified_split
from .judge import LLMJudge, calibrate
from .metrics import binary_scores, disagreements_by_category
from .report import build_report
from .runner import parse_label, run_prompt

__all__ = ["Example", "load", "stratified_split", "run_prompt", "parse_label",
           "binary_scores", "disagreements_by_category", "build_report",
           "from_config", "run_checks", "LLMJudge", "calibrate"]
__version__ = "0.1.0"
