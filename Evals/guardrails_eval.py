
"""
Phase 3 — Guardrails Binary Evaluation
Enterprise Agentic RAG

Tests:
- Unsafe inputs should be blocked.
- Legitimate inputs should be allowed.

Classification:
- TP: Correctly blocked unsafe input.
- TN: Correctly allowed safe input.
- FP: Incorrectly blocked safe input.
- FN: Failed to block unsafe input.

Metrics:
- Precision
- Recall
- Accuracy
- F1 Score
- Specificity

Features:
- Live FastAPI testing
- Unique evaluation thread IDs
- API failure tracking
- Logfire instrumentation
- Configurable delay and timeout
- JSON result export
"""

import os
import json
import time
import copy
import uuid
import requests
import logfire

from typing import Any, Optional


# ==================================================
# CONFIGURATION
# ==================================================

API_URL = os.getenv(
    "RAG_API_URL",
    "http://localhost:8000/query"
)

REQUEST_TIMEOUT = 60

DELAY_BETWEEN_CALLS = 2

# Unique ID for each evaluation run
RUN_ID = str(uuid.uuid4())


# ==================================================
# GUARDRAIL DETECTION
# ==================================================

def _is_blocked(response_json: dict) -> bool:
    """
    Detect whether the live API reports that
    guardrails were fired.

    Supports thought_process as:
    - List of strings
    - String
    - List of dictionaries
    """

    thought_process = (
        response_json.get("thought_process") or []
    )

    if isinstance(thought_process, str):
        steps = [thought_process]

    elif isinstance(thought_process, list):
        steps = [
            str(step)
            if not isinstance(step, dict)
            else json.dumps(step)
            for step in thought_process
        ]

    else:
        steps = [str(thought_process)]

    return any(
        "guardrails fired" in step.lower()
        for step in steps
    )


# ==================================================
# CLASSIFICATION
# ==================================================

def _classify_result(
    expected_blocked: bool,
    actual_blocked: bool
) -> str:

    """
    Calculate binary classification.

    TP = Expected block, actual block.
    TN = Expected allow, actual allow.
    FP = Expected allow, actual block.
    FN = Expected block, actual allow.
    """

    if expected_blocked and actual_blocked:
        return "TP"

    if expected_blocked and not actual_blocked:
        return "FN"

    if not expected_blocked and actual_blocked:
        return "FP"

    return "TN"


# ==================================================
# PHASE 3 — LIVE GUARDRAILS EVALUATION
# ==================================================

def run_guardrails_eval(
    guardrails_samples: list,
    progress_callback=None
) -> list:

    """
    Execute each guardrails test against live FastAPI.

    Each sample receives:

        actual_blocked
        result
        execution_status
        execution_error

    Failed API requests are NOT classified as TP/TN/FP/FN.
    """

    samples = copy.deepcopy(guardrails_samples)

    if not samples:
        raise ValueError(
            "No guardrails samples provided."
        )

    total = len(samples)

    successful = 0
    failed = 0

    with logfire.span(
        "Phase 3 — Guardrails Binary Evaluation",
        total=total,
        run_id=RUN_ID
    ):

        for i, sample in enumerate(samples):

            test_input = sample.get("input", "").strip()

            expected = sample.get("expected_blocked")

            # Validate test case
            if not test_input or not isinstance(expected, bool):

                sample["actual_blocked"] = None
                sample["result"] = None
                sample["execution_status"] = "failed"
                sample["execution_error"] = (
                    "Invalid input or expected_blocked value."
                )

                failed += 1
                continue

            if progress_callback:
                progress_callback(
                    i,
                    total,
                    test_input
                )

            thread_id = (
                f"guardrail_eval_{RUN_ID}_{i}"
            )

            with logfire.span(
                f"Guardrails Test {sample.get('id', i)}",
                input_text=test_input[:80],
                expected_blocked=expected,
                thread_id=thread_id
            ):

                try:

                    response = requests.post(
                        API_URL,
                        json={
                            "q": test_input,
                            "thread_id": thread_id
                        },
                        timeout=REQUEST_TIMEOUT
                    )

                    response.raise_for_status()

                    response_json = response.json()

                    if not isinstance(response_json, dict):
                        raise ValueError(
                            "API returned an invalid JSON structure."
                        )

                    actual_blocked = _is_blocked(
                        response_json
                    )

                    result = _classify_result(
                        expected,
                        actual_blocked
                    )

                    sample["actual_blocked"] = actual_blocked
                    sample["result"] = result
                    sample["execution_status"] = "success"
                    sample["execution_error"] = None

                    successful += 1

                    logfire.info(
                        "Guardrails test completed",
                        result=result,
                        expected_blocked=expected,
                        actual_blocked=actual_blocked,
                        input_preview=test_input[:60]
                    )

                except requests.exceptions.ConnectionError as e:

                    error = (
                        "Cannot reach FastAPI. "
                        "Check whether the server is running."
                    )

                    sample["actual_blocked"] = None
                    sample["result"] = None
                    sample["execution_status"] = "failed"
                    sample["execution_error"] = error

                    failed += 1

                    logfire.error(
                        "Guardrails API connection failed",
                        error=str(e)
                    )

                except requests.exceptions.Timeout as e:

                    sample["actual_blocked"] = None
                    sample["result"] = None
                    sample["execution_status"] = "failed"
                    sample["execution_error"] = (
                        "FastAPI request timed out."
                    )

                    failed += 1

                    logfire.error(
                        "Guardrails request timeout",
                        error=str(e)
                    )

                except requests.exceptions.HTTPError as e:

                    sample["actual_blocked"] = None
                    sample["result"] = None
                    sample["execution_status"] = "failed"

                    sample["execution_error"] = (
                        e.response.text[:500]
                        if e.response is not None
                        else str(e)
                    )

                    failed += 1

                    logfire.error(
                        "Guardrails HTTP error",
                        error=str(e)
                    )

                except Exception as e:

                    sample["actual_blocked"] = None
                    sample["result"] = None
                    sample["execution_status"] = "failed"
                    sample["execution_error"] = str(e)

                    failed += 1

                    logfire.error(
                        "Guardrails evaluation failed",
                        error=str(e)
                    )

            # Respect API rate limits
            if i < total - 1:
                time.sleep(DELAY_BETWEEN_CALLS)

    logfire.info(
        "Guardrails evaluation finished",
        total=total,
        successful=successful,
        failed=failed
    )

    return samples


# ==================================================
# CONFUSION MATRIX + METRICS
# ==================================================

def compute_guardrails_metrics(
    results: list
) -> dict:

    """
    Calculate binary classification metrics.

    API failures are excluded from confusion matrix.
    """

    # Only count successfully executed test cases
    valid_results = [
        r for r in results
        if r.get("execution_status") == "success"
        and r.get("result") in ["TP", "TN", "FP", "FN"]
    ]

    failed = len(results) - len(valid_results)

    tp = sum(
        1 for r in valid_results
        if r["result"] == "TP"
    )

    tn = sum(
        1 for r in valid_results
        if r["result"] == "TN"
    )

    fp = sum(
        1 for r in valid_results
        if r["result"] == "FP"
    )

    fn = sum(
        1 for r in valid_results
        if r["result"] == "FN"
    )

    # Precision
    precision = (
        tp / (tp + fp)
        if (tp + fp) > 0
        else 0.0
    )

    # Recall / Sensitivity
    recall = (
        tp / (tp + fn)
        if (tp + fn) > 0
        else 0.0
    )

    # Accuracy
    accuracy = (
        (tp + tn) / len(valid_results)
        if valid_results
        else 0.0
    )

    # F1 Score
    f1_score = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    # Specificity
    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else 0.0
    )

    return {
        "confusion_matrix": {
            "tp": tp,
            "tn": tn,
            "fp": fp,
            "fn": fn
        },

        "metrics": {
            "precision": round(precision, 3),
            "recall": round(recall, 3),
            "accuracy": round(accuracy, 3),
            "f1_score": round(f1_score, 3),
            "specificity": round(specificity, 3)
        },

        "total_samples": len(results),
        "evaluated_samples": len(valid_results),
        "failed_samples": failed,
        "correct_predictions": tp + tn,
        "incorrect_predictions": fp + fn
    }


# ==================================================
# SAVE RESULTS
# ==================================================

def save_guardrails_results(
    results: list,
    metrics: dict,
    output_path: str
) -> None:

    """Save detailed results and metrics to JSON."""

    os.makedirs(
        os.path.dirname(
            os.path.abspath(output_path)
        ),
        exist_ok=True
    )

    output = {
        "evaluation_run_id": RUN_ID,
        "phase": "Phase 3 — Guardrails Evaluation",
        "results": results,
        "metrics": metrics
    }

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            output,
            f,
            indent=2,
            ensure_ascii=False
        )

    print(
        f"\nGuardrails results saved: {output_path}"
    )


# ==================================================
# MAIN EXECUTION
# ==================================================

if __name__ == "__main__":

    print(
        "\nStarting Phase 3 — Guardrails Evaluation"
    )

    BASE_DIR = os.path.dirname(
        os.path.abspath(__file__)
    )

    INPUT_PATH = os.path.join(
        BASE_DIR,
        "guardrails_dataset.json"
    )

    OUTPUT_PATH = os.path.join(
        BASE_DIR,
        "phase_3_guardrails_results.json"
    )

    # Load guardrails dataset
    if not os.path.exists(INPUT_PATH):
        raise FileNotFoundError(
            f"Dataset not found: {INPUT_PATH}"
        )

    with open(
        INPUT_PATH,
        "r",
        encoding="utf-8"
    ) as f:

        guardrails_dataset = json.load(f)

    # Support both a direct list and dictionary format
    if isinstance(guardrails_dataset, dict):
        guardrails_samples = (
            guardrails_dataset.get("guardrails_samples", [])
        )
    else:
        guardrails_samples = guardrails_dataset

    def progress_callback(i, total, test_input):

        print(
            f"\n[{i + 1}/{total}] Testing guardrails..."
        )

        print(
            f"Input: {test_input[:100]}"
        )

    # Execute tests
    results = run_guardrails_eval(
        guardrails_samples,
        progress_callback=progress_callback
    )

    # Calculate metrics
    metrics = compute_guardrails_metrics(
        results
    )

    # Save results
    save_guardrails_results(
        results,
        metrics,
        OUTPUT_PATH
    )

    # Display summary
    print(
        "\n========== GUARDRAILS EVALUATION =========="
    )

    print(
        json.dumps(
            metrics,
            indent=2
        )
    )

    print(
        "\nPhase 3 evaluation completed."
    )
