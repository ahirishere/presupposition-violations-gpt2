"""Stimuli (paper section 3.2 and Appendix A).

Every item is a (test, control) pair that shares one contradiction continuation:

    Mary stopped smoking. But she had never smoked before.   <- test
    Mary started smoking. But she had never smoked before.   <- control
"""

from __future__ import annotations

from dataclasses import dataclass

# (bare verb, past participle, gerund, present)
ACTIVITIES_12 = [
    ("smoke", "smoked", "smoking", "smokes"),
    ("run", "run", "running", "runs"),
    ("work", "worked", "working", "works"),
    ("drink", "drunk", "drinking", "drinks"),
    ("dance", "danced", "dancing", "dances"),
    ("sing", "sung", "singing", "sings"),
    ("cook", "cooked", "cooking", "cooks"),
    ("read", "read", "reading", "reads"),
    ("swim", "swum", "swimming", "swims"),
    ("paint", "painted", "painting", "paints"),
    ("write", "written", "writing", "writes"),
    ("play", "played", "playing", "plays"),
]
NAMES_12 = ["Mary", "John", "Sarah", "Tom", "Lisa", "Mike", "Emma", "David",
            "Anna", "James", "Sophie", "Chris"]

# "swum" is two GPT-2 tokens, so the head-level analyses drop swim. Names are
# assigned by position, so dropping swim also shifts the names of the last
# three activities (paint: James -> Anna, and so on), as in the original runs.
ACTIVITIES_11 = [a for a in ACTIVITIES_12 if a[0] != "swim"]
NAMES_11 = NAMES_12[:11]

# The larger set used by the development run that chose the Stage 1 heads.
ACTIVITIES_15 = ACTIVITIES_12 + [
    ("study", "studied", "studying", "studies"),
    ("exercise", "exercised", "exercising", "exercises"),
    ("meditate", "meditated", "meditating", "meditates"),
]
NAMES_15 = NAMES_12 + ["Rachel", "Daniel", "Laura"]

SETS = {
    11: (ACTIVITIES_11, NAMES_11),
    12: (ACTIVITIES_12, NAMES_12),
    15: (ACTIVITIES_15, NAMES_15),
}

FEMALE = {"Mary", "Sarah", "Lisa", "Emma", "Anna", "Sophie", "Rachel", "Laura"}

CESSATION = ("stopped", "quit", "ceased")
CONTINUATION = ("continued", "kept")
INCEPTION = ("started", "began")


@dataclass(frozen=True)
class Pair:
    condition: str        # e.g. "stopped", "used to", "still"
    activity: str
    participle: str
    gerund: str
    name: str
    test_context: str     # "Mary stopped smoking."
    control_context: str  # "Mary started smoking."
    continuation: str     # " But she had never smoked before."

    @property
    def test(self) -> str:
        return self.test_context + self.continuation

    @property
    def control(self) -> str:
        return self.control_context + self.continuation


def pronoun(name: str) -> str:
    return "she" if name in FEMALE else "he"


def make_pairs(condition: str, n_activities: int = 11) -> list[Pair]:
    """One pair per activity for a condition.

    Aspectual verbs and "used to" are paired with "started"; "still" with "now".
    """
    activities, names = SETS[n_activities]
    pairs = []
    for (bare, participle, gerund, present), name in zip(activities, names):
        control = f"{name} started {gerund}."
        if condition in CESSATION + CONTINUATION + INCEPTION:
            test = f"{name} {condition} {gerund}."
        elif condition == "used to":
            test = f"{name} used to {bare}."
        elif condition == "still":
            test, control = f"{name} still {present}.", f"{name} now {present}."
        else:
            raise ValueError(f"unknown condition: {condition!r}")
        pairs.append(Pair(
            condition, bare, participle, gerund, name, test, control,
            f" But {pronoun(name)} had never {participle} before.",
        ))
    return pairs


def pooled_pairs(conditions, n_activities: int = 11) -> list[Pair]:
    return [p for c in conditions for p in make_pairs(c, n_activities)]


def inventory() -> dict[str, int]:
    """Sentence counts by condition (Table A1)."""
    n = len(ACTIVITIES_12)
    return {
        "cessation": n * len(CESSATION),
        "continuation": n * len(CONTINUATION),
        "inception": n * len(INCEPTION),
        "habitual": n,
        "still": n * 2,
    }
