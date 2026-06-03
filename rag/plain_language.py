"""Plain-language explanation layer for legal charges and outcomes."""

from __future__ import annotations

import logging
import os
from typing import Any

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate

load_dotenv()

LOGGER = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s - %(message)s")

CHARGE_PROMPT = PromptTemplate.from_template(
    """Explain these Indian legal charges in plain English for a non-lawyer.

Charges: {charges}
Case context: {case_context}

For each charge, explain what it usually means, the broad maximum penalty if commonly known, and what it means for the accused. Avoid legal jargon and acknowledge uncertainty where the context is incomplete."""
)

OUTCOME_PROMPT = PromptTemplate.from_template(
    """Explain this case outcome in one plain-English sentence.

Outcome: {outcome}
Case context: {case_context}"""
)

COMMON_CHARGE_EXPLANATIONS = {
    "420": "cheating and dishonestly inducing delivery of property, often punishable with imprisonment up to seven years and fine",
    "468": "forgery for the purpose of cheating, often punishable with imprisonment up to seven years and fine",
    "471": "using a forged document as genuine, usually punished as if the person had forged it",
    "498A": "cruelty by a husband or his relatives, often punishable with imprisonment up to three years and fine",
    "406": "criminal breach of trust, often punishable with imprisonment up to three years, fine, or both",
    "124A": "sedition under the IPC, a highly scrutinized offence involving incitement against the State",
    "153A": "promoting enmity between groups, often punishable depending on the setting and harm alleged",
    "302": "murder, punishable with life imprisonment or death in the gravest cases",
}


def _load_llm() -> Any | None:
    """Load the configured Hugging Face LLM when an API token is available.

    Args:
        None.

    Returns:
        A LangChain-compatible LLM, or ``None`` when no LLM is available.
    """
    if not os.getenv("HF_TOKEN"):
        return None
    try:
        from langchain_community.llms import HuggingFaceHub

        return HuggingFaceHub(
            repo_id="google/flan-t5-base",
            huggingfacehub_api_token=os.getenv("HF_TOKEN"),
            model_kwargs={"temperature": 0.1, "max_length": 512},
        )
    except Exception as exc:  # noqa: BLE001 - LLM layer must degrade safely.
        LOGGER.warning("Could not initialize HuggingFaceHub; using template fallback: %s", exc)
        return None


def _section_number(section: str) -> str | None:
    """Extract the first numeric section identifier from a charge string.

    Args:
        section: IPC or BNS section label.

    Returns:
        Parsed section number, or ``None`` when no section number is present.
    """
    import re

    match = re.search(r"\d+[A-Z]?", section.upper())
    return match.group(0) if match else None


def _template_translate_charges(ipc_sections: list[str], case_context: str) -> str:
    """Produce a deterministic plain-language explanation without an LLM.

    Args:
        ipc_sections: IPC or BNS section labels to explain.
        case_context: Case facts or judgement text used as surrounding context.

    Returns:
        Plain-language explanation generated from local templates.
    """
    if not ipc_sections:
        return "No IPC or BNS sections were provided, so there are no charges to explain."
    lines = []
    for section in ipc_sections:
        number = _section_number(section)
        explanation = COMMON_CHARGE_EXPLANATIONS.get(number or "", "a legal charge whose exact penalty depends on the statute text and facts")
        lines.append(f"{section}: This generally refers to {explanation}. In this case, it should be read with the surrounding facts: {case_context[:220]}...")
    return "\n".join(lines)


def translate_charges(ipc_sections: list[str], case_context: str) -> str:
    """Explain IPC/BNS charges in plain English for non-lawyer users.

    Args:
        ipc_sections: IPC or BNS section labels to explain.
        case_context: Case facts or judgement text used as surrounding context.

    Returns:
        Plain-language explanation of the supplied charges.
    """
    llm = _load_llm()
    if llm is None:
        return _template_translate_charges(ipc_sections, case_context)
    chain = CHARGE_PROMPT | llm | StrOutputParser()
    return chain.invoke({"charges": ", ".join(ipc_sections), "case_context": case_context})


def summarize_outcome(outcome_entity: str, case_context: str) -> str:
    """Summarize a legal outcome in one plain-English sentence.

    Args:
        outcome_entity: Extracted case outcome label or phrase.
        case_context: Case facts or judgement text used as surrounding context.

    Returns:
        One-sentence plain-language outcome summary.
    """
    llm = _load_llm()
    if llm is None:
        outcome = outcome_entity or "the recorded outcome"
        return f"In plain English, '{outcome}' means the court reached that result based on the case record, and the practical effect depends on the order described in the judgement."
    chain = OUTCOME_PROMPT | llm | StrOutputParser()
    return chain.invoke({"outcome": outcome_entity, "case_context": case_context})


def main() -> None:
    """Print a sample plain-language explanation.

    Args:
        None.

    Returns:
        None.
    """
    context = "The accused used forged approval letters before the bank and was convicted."
    print(translate_charges(["Section 420 IPC", "Section 468 IPC"], context))
    print(summarize_outcome("convicted", context))


if __name__ == "__main__":
    main()
