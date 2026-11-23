
"""
Phase 1 — Live Pipeline Execution
Enterprise Agentic RAG Evaluation

Responsibilities:
1. Load golden evaluation dataset.
2. Call the running FastAPI /query endpoint.
3. Capture actual responses.
4. Extract actual retrieved contexts.
5. Detect executed tools/nodes from thought_process.
6. Record API errors without contaminating evaluation data.
7. Save enriched evaluation dataset.
"""

import os
import time
import copy
import json
import uuid
import requests
import logfire

from typing import Any, Optional, Callable
from requests.exceptions import (
    ConnectionError,
    Timeout,
    RequestException,
)


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

API_URL = os.getenv(
    "RAG_API_URL",
    "http://localhost:8000/query"
)

RESPONSE_TRUNCATE = 300
DELAY_BETWEEN_CALLS = 20
REQUEST_TIMEOUT = 120

MAX_CONTEXTS = 5


# --------------------------------------------------
# TOOL / NODE DETECTION
# --------------------------------------------------

def detect_tool(thought_process: Any) -> str:
    """
    Detect the execution path from FastAPI thought_process.

    Technical       -> retrieve_documents
    Conversational  -> direct_answer
    Memory          -> direct_answer
    Guardrails      -> guardrails
    """

    if isinstance(thought_process, list):
        joined = " ".join(
            str(item) for item in thought_process
        ).lower()

    elif isinstance(thought_process, str):
        joined = thought_process.lower()

    else:
        joined = str(thought_process).lower()

    if "guardrails fired" in joined:
        return "guardrails"

    if "intent: technical" in joined:
        return "retrieve_documents"

    if "search term:" in joined:
        return "retrieve_documents"

    if "context retrieved" in joined:
        return "retrieve_documents"

    if "conversational" in joined:
        return "direct_answer"

    if "intent: memory" in joined or "memory" in joined:
        return "direct_answer"

    return "unknown"


# --------------------------------------------------
# CONTEXT EXTRACTION
# --------------------------------------------------

def extract_contexts(sources: Any) -> list:
    """
    Extract actual document text from FastAPI sources.

    Supports:
    - List of strings
    - List of dictionaries
    - LangChain-style document dictionaries
    """

    if not isinstance(sources, list):
        return []

    contexts = []

    for source in sources:

        if isinstance(source, str):
            content = source

        elif isinstance(source, dict):
            content = (
                source.get("page_content")
                or source.get("content")
                or source.get("text")
                or source.get("document")
                or ""
            )

        else:
            content = getattr(
                source,
                "page_content",
                ""
            )

        if content and str(content).strip():
            contexts.append(str(content).strip())

        if len(contexts) >= MAX_CONTEXTS:
            break

    return contexts


# --------------------------------------------------
# PROGRESS CALLBACK
# --------------------------------------------------

def report_progress(
    callback: Optional[Callable],
    index: int,
    total: int,
    question: str,
    stage: str,
    response: str = ""
):
    """Safely report evaluation progress."""

    if callback:
        callback(
            index,
            total,
            question,
            stage,
            response
        )


# --------------------------------------------------
# PHASE 1 — LIVE PIPELINE
# --------------------------------------------------

def run_pipeline(
    golden_dataset: dict,
    progress_callback=None
) -> dict:

    """
    Enrich golden_dataset with real FastAPI results.

    Captures:
        actual_response
        actual_contexts
        actual_tools_called
        execution_status
        execution_error

    Returns:
        Updated deep copy of golden_dataset.
    """

    dataset = copy.deepcopy(golden_dataset)

    samples = dataset.get("rag_samples", [])

    if not samples:
        raise ValueError(
            "Golden dataset contains no rag_samples."
        )

    total = len(samples)

    # Unique ID prevents thread collisions
    run_id = str(uuid.uuid4())

    dataset["evaluation_run_id"] = run_id
    dataset["phase_1_status"] = "running"

    successful = 0
    failed = 0

    with logfire.span(
        "Phase 1 — Live Pipeline Execution",
        total_samples=total,
        run_id=run_id
    ):

        for i, sample in enumerate(samples):

            question = sample.get("question", "").strip()

            if not question:
                sample["actual_response"] = ""
                sample["actual_contexts"] = []
                sample["actual_tools_called"] = ["unknown"]
                sample["execution_status"] = "failed"
                sample["execution_error"] = (
                    "Question is missing."
                )

                failed += 1
                continue

            report_progress(
                progress_callback,
                i,
                total,
                question,
                "calling"
            )

            thread_id = f"eval_{run_id}_{i}"

            with logfire.span(
                f"Live Query {i + 1}/{total}",
                question=question[:80],
                domain=sample.get("domain", ""),
                thread_id=thread_id
            ):

                try:

                    resp = requests.post(
                        API_URL,
                        json={
                            "q": question,
                            "thread_id": thread_id
                        },
                        timeout=REQUEST_TIMEOUT
                    )

                    resp.raise_for_status()

                    data = resp.json()

                    # Extract actual answer
                    raw_answer = data.get("answer") or ""

                    if not isinstance(raw_answer, str):
                        raw_answer = str(raw_answer)

                    # Extract actual thought process
                    thought_process = (
                        data.get("thought_process") or []
                    )

                    # Extract actual retrieved contexts
                    sources = data.get("sources") or []

                    actual_contexts = extract_contexts(
                        sources
                    )

                    detected_tool = detect_tool(
                        thought_process
                    )

                    # Store actual execution results
                    sample["actual_response"] = (
                        raw_answer[:RESPONSE_TRUNCATE]
                    )

                    sample["actual_contexts"] = (
                        actual_contexts
                    )

                    sample["actual_tools_called"] = [
                        detected_tool
                    ]

                    sample["execution_status"] = "success"
                    sample["execution_error"] = None

                    successful += 1

                    logfire.info(
                        "Live query completed",
                        sample_number=i + 1,
                        detected_tool=detected_tool,
                        response_chars=len(raw_answer),
                        context_chunks=len(actual_contexts)
                    )

                except ConnectionError as e:

                    error = (
                        "Cannot connect to FastAPI. "
                        "Check whether the server is running."
                    )

                    sample["actual_response"] = ""
                    sample["actual_contexts"] = []
                    sample["actual_tools_called"] = ["unknown"]
                    sample["execution_status"] = "failed"
                    sample["execution_error"] = error

                    failed += 1

                    logfire.error(
                        "FastAPI connection failed",
                        error=str(e)
                    )

                except Timeout as e:

                    error = "FastAPI request timed out."

                    sample["actual_response"] = ""
                    sample["actual_contexts"] = []
                    sample["actual_tools_called"] = ["unknown"]
                    sample["execution_status"] = "failed"
                    sample["execution_error"] = error

                    failed += 1

                    logfire.error(
                        "API request timeout",
                        error=str(e)
                    )

                except requests.HTTPError as e:

                    response_text = (
                        e.response.text[:500]
                        if e.response is not None
                        else str(e)
                    )

                    sample["actual_response"] = ""
                    sample["actual_contexts"] = []
                    sample["actual_tools_called"] = ["unknown"]
                    sample["execution_status"] = "failed"
                    sample["execution_error"] = response_text

                    failed += 1

                    logfire.error(
                        "FastAPI HTTP error",
                        error=response_text
                    )

                except (ValueError, RequestException, Exception) as e:

                    sample["actual_response"] = ""
                    sample["actual_contexts"] = []
                    sample["actual_tools_called"] = ["unknown"]
                    sample["execution_status"] = "failed"
                    sample["execution_error"] = str(e)

                    failed += 1

                    logfire.error(
                        "Live pipeline execution failed",
                        error=str(e)
                    )

            report_progress(
                progress_callback,
                i,
                total,
                question,
                "done",
                sample.get("actual_response", "")
            )

            # Respect Groq RPM limits
            if i < total - 1:
                time.sleep(DELAY_BETWEEN_CALLS)

    # Final execution summary
    dataset["phase_1_status"] = (
        "completed" if failed == 0 else
        "completed_with_errors"
    )

    dataset["phase_1_summary"] = {
        "total_samples": total,
        "successful": successful,
        "failed": failed,
        "run_id": run_id
    }

    logfire.info(
        "Phase 1 completed",
        total=total,
        successful=successful,
        failed=failed
    )

    return dataset


# --------------------------------------------------
# SAVE RESULTS
# --------------------------------------------------

def save_results(
    dataset: dict,
    path: str
) -> None:

    """Save enriched dataset as JSON."""

    os.makedirs(
        os.path.dirname(os.path.abspath(path)),
        exist_ok=True
    )

    with open(
        path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            dataset,
            f,
            indent=2,
            ensure_ascii=False
        )

    print(f"\nEvaluation results saved: {path}")


# --------------------------------------------------
# LOAD GOLDEN DATASET
# --------------------------------------------------

def load_golden_dataset() -> dict:

    """Load golden_dataset.json from current directory."""

    golden_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "golden_dataset.json"
    )

    if not os.path.exists(golden_path):
        raise FileNotFoundError(
            f"Golden dataset not found: {golden_path}"
        )

    with open(
        golden_path,
        "r",
        encoding="utf-8"
    ) as f:

        return json.load(f)


# --------------------------------------------------
# MAIN EXECUTION
# --------------------------------------------------

if __name__ == "__main__":

    print("\nStarting Phase 1 — Live Pipeline Evaluation")

    golden_dataset = load_golden_dataset()

    def progress(
        i,
        total,
        question,
        stage,
        response=""
    ):

        if stage == "calling":
            print(
                f"\n[{i + 1}/{total}] Calling API..."
            )
            print(f"Question: {question[:100]}")

        elif stage == "done":
            print(
                f"Completed: {response[:100]}"
            )

    enriched_dataset = run_pipeline(
        golden_dataset,
        progress_callback=progress
    )

    output_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "phase_1_results.json"
    )

    save_results(
        enriched_dataset,
        output_path
    )

    print("\n========== PHASE 1 SUMMARY ==========")

    print(
        json.dumps(
            enriched_dataset["phase_1_summary"],
            indent=2
        )
    )

    print("\nPhase 1 execution finished.")
