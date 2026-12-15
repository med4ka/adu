"""The label space.

Six classes, not twenty. Six is enough to show a learning curve, an error
analysis and per-class recall, and it is small enough that 200 hand-labelled
rows can cover it evenly. Adding a seventh class later costs one migration;
starting with twenty costs a labelling week that most solo projects never finish.

Labels are English for code and file names. The `id_name` carries the Indonesian
word used on the source site, because annotators work in Indonesian and a
mismatch between the sheet and the code is how label drift starts.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Label:
    name: str
    id_name: str
    definition: str


# Order is stable and used as the column order everywhere: the label index in the
# dataset, the order of `model.classes_`, and the row order in the report.
LABELS: tuple[Label, ...] = (
    Label(
        "fraud",
        "penipuan",
        "Scam, phishing, fake investment, unauthorised transaction, or a seller "
        "who took payment and did not deliver.",
    ),
    Label(
        "harassment",
        "perundungan",
        "Threats, doxxing, sustained abuse, or sexual harassment directed at a "
        "person or group.",
    ),
    Label(
        "illegal_content",
        "konten_ilegal",
        "Gambling, narcotics, piracy, unlicensed products, or content prohibited "
        "by Indonesian law.",
    ),
    Label(
        "impersonation",
        "peniruan_identitas",
        "A fake account, brand, or official body presented as the real one.",
    ),
    Label(
        "service_failure",
        "gangguan_layanan",
        "A service that is down, slow, misconfigured, or bills incorrectly -- "
        "the complaint is about the operator, not about a person.",
    ),
    Label(
        "other",
        "lainnya",
        "Anything that fits none of the above, including questions and requests "
        "for information.",
    ),
)

LABEL_NAMES: tuple[str, ...] = tuple(label.name for label in LABELS)
LABEL_INDEX: dict[str, int] = {name: i for i, name in enumerate(LABEL_NAMES)}
ID_TO_LABEL: dict[str, str] = {label.id_name: label.name for label in LABELS}


def label_from_id(id_name: str) -> str:
    """Map an Indonesian label from an annotation sheet to the code name."""
    key = id_name.strip().lower()
    if key not in ID_TO_LABEL:
        raise KeyError(f"unknown label: {id_name!r}; expected one of {sorted(ID_TO_LABEL)}")
    return ID_TO_LABEL[key]


def label_definition(name: str) -> str:
    for label in LABELS:
        if label.name == name:
            return label.definition
    raise KeyError(f"unknown label: {name!r}")
