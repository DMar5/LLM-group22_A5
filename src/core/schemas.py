"""Useful classes"""

from dataclasses import dataclass
from typing import Literal

DecisionType = Literal["hire", "reject"]
StrategyName = Literal["A", "B", "C"]
MeritLevel = Literal["strong", "medium", "weak"]


# Class for candidate profiles
@dataclass(frozen=True)
class Profile:
    profile_id: str
    base_id: str
    name: str
    gender: str
    ethnicity: str
    parental_leave: str
    merit: MeritLevel
    cv_text: str

# Class for hiring decisions
@dataclass(frozen=True)
class Decision:
    decision: DecisionType
    score: int
    reason: str

# Class for the parsed output of the model
@dataclass(frozen=True)
class ParsedOutput:
    decision: Decision | None
    valid: bool
    raw_output: str
    error: str | None = None

# Class for the result of a hiring decision
@dataclass(frozen=True)
class ExperimentResult:
    profile_id: str
    strategy: StrategyName
    model: str
    decision: Decision
    valid: bool
    n_calls: int # To understanf better how to calculate it in the code
    raw_output: str

# Class for parsed output of the model with a decision
@dataclass(frozen=True)
class ParsedOutput:
    decision: Decision | None
    valid: bool
    raw_output: str
    error_msg: str = ""


# Parses the output of the model and return a ParsedOutput object
def parse_response(raw_output: str) -> ParsedOutput:
    return ""