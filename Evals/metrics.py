
"""
Phase 2 — RAGAS + Tool Correctness Evaluation
Enterprise Agentic RAG

Metrics:
1. Faithfulness
2. Answer Relevancy
3. Context Precision
4. Context Recall
5. Answer Correctness
6. Tool Correctness (Jaccard Similarity)

Features:
- Dedicated JUDGE_GROQ API key
- Modern RAGAS embedding interface
- Local Hugging Face embeddings
- Sequential scoring to control Groq TPM
- Configurable cooldowns
- Failed samples excluded
- Missing references handled per metric
- Individual metric error handling
- Logfire instrumentation
"""

import os
import asyncio
import logfire
import pandas as pd

from typing import Optional
from openai import AsyncOpenAI

from ragas.llms import llm_factory
from ragas.embeddings.base import embedding_factory

from ragas.metrics.collections import (
    Faithfulness,
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall,
    AnswerCorrectness,
)

# ==================================================
# CONFIGURATION
# ==================================================

GROQ_BASE_URL = "https://api.groq.com/openai/v1"

# Updated Groq judge model
JUDGE_MODEL = os.getenv(
    "JUDGE_MODEL",
    "llama-3.3-70b-versatile"
)

# Rate-limit configuration
COOLDOWN_STANDARD = int(
    os.getenv("EVAL_COOLDOWN_STANDARD", "62")
)

COOLDOWN_MINI = int(
    os.getenv("EVAL_COOLDOWN_MINI", "40")
)

GENERAL_BATCH_SIZE = 1

# Context configuration
CONTEXT_TRUNCATE = 800
CONTEXT_LIMIT = 2

# Local embedding model
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# ==================================================
# BUILD JUDGE
# ==================================================

def _build_judge():

    """
    Initialize Groq LLM and modern local embeddings.

    Uses JUDGE_GROQ exclusively.
    Does not fall back to production GROQ_API_KEY.
    """

    api_key = os.getenv("JUDGE_GROQ")

    if not api_key:
        raise EnvironmentError(
            "JUDGE_GROQ is missing from environment variables."
        )

    client = AsyncOpenAI(
        api_key=api_key,
        base_url=GROQ_BASE_URL
    )

    judge_llm = llm_factory(
        JUDGE_MODEL,
        provider="openai",
        client=client
    )

    # Modern RAGAS embedding interface
    embeddings = embedding_factory(
        provider="huggingface",
        model=EMBEDDING_MODEL,
    )

    return judge_llm, embeddings

# ==================================================
# COOLDOWN
# ==================================================

async def _cooldown(
    seconds: int,
    label: str,
    status_cb=None
):

    """
    Wait between experiments or samples.

    Uses full seconds instead of dropping
    remaining seconds through integer division.
    """

    msg = (
        f"Cooldown: {seconds}s after {label} "
        "(Groq rate-limit protection)..."
    )

    if status_cb:
        status_cb(msg)

    await asyncio.sleep(seconds)

    if status_cb:
        status_cb(
            "Cooldown completed. Starting next experiment."
        )

# ==================================================
# PREPARE SAMPLES
# ==================================================

def _prep_samples(golden_dataset: dict) -> list:

    """
    Prepare successful Phase 1 samples.

    Important:
    - Only actual_response is used.
    - Only actual_contexts are used.
    - Expected contexts are NEVER used as fallback.
    - Failed Phase 1 samples are excluded.
    """

    valid = []

    for sample in golden_dataset.get("rag_samples", []):

        response = sample.get(
            "actual_response",
            ""
        )

        status = sample.get(
            "execution_status",
            "success"
        )

        # Exclude failed executions
        if status != "success":
            continue

        if not isinstance(response, str) or not response.strip():
            continue

        # Actual contexts only
        raw_contexts = sample.get(
            "actual_contexts"
        ) or []

        if not isinstance(raw_contexts, list):
            raw_contexts = []

        contexts = []

        for context in raw_contexts[:CONTEXT_LIMIT]:

            if isinstance(context, dict):
                context = (
                    context.get("page_content")
                    or context.get("content")
                    or context.get("text")
                    or ""
                )

            if isinstance(context, str) and context.strip():

                contexts.append(
                    context.strip()[:CONTEXT_TRUNCATE]
                )

        prepared = {
            **sample,
            "actual_contexts": contexts
        }

        # Prefer full answer if Phase 1 stores it.
        # Otherwise use actual_response as provided.
        prepared["actual_response"] = (
            sample.get("actual_response_full")
            or response
        )

        valid.append(prepared)

    return valid

# ==================================================
# SCORE DATAFRAME
# ==================================================

def _score_df(
    metric_key: str,
    samples: list,
    scores
) -> pd.DataFrame:

    """
    Convert RAGAS scores into DataFrame.
    Failed individual scores remain NaN.
    """

    rows = []

    for sample, result in zip(samples, scores):

        if result is None:
            value = float("nan")
        else:
            value = float(result.value)

        rows.append({
            "question": sample["question"][:65],
            metric_key: round(value, 3)
            if pd.notna(value) else float("nan")
        })

    return pd.DataFrame(rows)

# ==================================================
# BATCH SCORING
# ==================================================

async def _batched_score(
    metric,
    inputs: list,
    samples: list,
    status_cb=None,
    label: str = ""
) -> list:

    """
    Score samples sequentially in small batches.

    Individual failures do not discard other scores.
    """

    all_scores = []

    total = len(inputs)

    batches = [
        inputs[i:i + GENERAL_BATCH_SIZE]
        for i in range(
            0,
            total,
            GENERAL_BATCH_SIZE
        )
    ]

    for batch_index, batch in enumerate(batches):

        if batch_index > 0:

            await _cooldown(
                COOLDOWN_MINI,
                f"{label} sample {batch_index + 1}",
                status_cb
            )

        try:

            scores = await metric.abatch_score(batch)

            all_scores.extend(scores)

        except Exception as e:

            # Preserve dataset alignment
            all_scores.extend(
                [None] * len(batch)
            )

            logfire.error(
                "Metric batch failed",
                metric=label,
                batch=batch_index + 1,
                error=str(e)
            )

            if status_cb:
                status_cb(
                    f"Warning: {label} batch "
                    f"{batch_index + 1} failed: {str(e)[:150]}"
                )

    return all_scores

# ==================================================
# METRIC EXECUTION HELPER
# ==================================================

async def _run_metric(
    name: str,
    metric,
    samples: list,
    inputs: list,
    status_cb=None
) -> pd.DataFrame:

    """
    Execute one RAGAS metric independently.
    """

    with logfire.span(
        f"Evaluation Metric — {name}",
        total_samples=len(samples)
    ):

        scores = await _batched_score(
            metric=metric,
            inputs=inputs,
            samples=samples,
            status_cb=status_cb,
            label=name
        )

        df = _score_df(
            name.lower().replace(" ", "_"),
            samples,
            scores
        )

        valid_scores = df[
            name.lower().replace(" ", "_")
        ].dropna()

        average = (
            round(valid_scores.mean(), 3)
            if not valid_scores.empty
            else None
        )

        logfire.info(
            f"{name} completed",
            average=average,
            successful_scores=len(valid_scores),
            total=len(samples)
        )

        return df

# ==================================================
# PHASE 2 — RUN ALL METRICS
# ==================================================

async def run_all_metrics(
    golden_dataset: dict,
    status_cb=None
) -> dict:

    """
    Execute all 6 evaluation experiments.

    Returns:
        {
            "faithfulness": DataFrame,
            "answer_relevancy": DataFrame,
            "context_precision": DataFrame,
            "context_recall": DataFrame,
            "answer_correctness": DataFrame,
            "tool_correctness": DataFrame
        }
    """

    judge_llm, ragas_embeddings = _build_judge()

    samples = _prep_samples(golden_dataset)

    if not samples:

        raise ValueError(
            "No successful samples with actual_response found. "
            "Run Phase 1 first."
        )

    results = {}

    logfire.info(
        "Starting Phase 2",
        total_samples=len(samples),
        judge_model=JUDGE_MODEL
    )

    with logfire.span(
        "Phase 2 — RAGAS + Tool Correctness",
        total_samples=len(samples)
    ):

        # ------------------------------------------
        # EXPERIMENT 1 — FAITHFULNESS
        # ------------------------------------------

        if status_cb:
            status_cb(
                f"Experiment 1/6 — Faithfulness ({len(samples)} samples)"
            )

        faith_samples = [
            s for s in samples
            if s["actual_contexts"]
        ]

        if faith_samples:

            inputs = [
                {
                    "user_input": s["question"],
                    "response": s["actual_response"],
                    "retrieved_contexts": s["actual_contexts"]
                }
                for s in faith_samples
            ]

            results["faithfulness"] = await _run_metric(
                "Faithfulness",
                Faithfulness(llm=judge_llm),
                faith_samples,
                inputs,
                status_cb
            )

        else:
            results["faithfulness"] = pd.DataFrame(
                columns=["question", "faithfulness"]
            )

        await _cooldown(
            COOLDOWN_STANDARD,
            "Faithfulness",
            status_cb
        )

        # ------------------------------------------
        # EXPERIMENT 2 — ANSWER RELEVANCY
        # ------------------------------------------

        if status_cb:
            status_cb(
                f"Experiment 2/6 — Answer Relevancy ({len(samples)} samples)"
            )

        inputs = [
            {
                "user_input": s["question"],
                "response": s["actual_response"]
            }
            for s in samples
        ]

        results["answer_relevancy"] = await _run_metric(
            "Answer Relevancy",
            AnswerRelevancy(
                llm=judge_llm,
                embeddings=ragas_embeddings
            ),
            samples,
            inputs,
            status_cb
        )

        await _cooldown(
            COOLDOWN_STANDARD,
            "Answer Relevancy",
            status_cb
        )

        # ------------------------------------------
        # REFERENCE-BASED SAMPLE FILTER
        # ------------------------------------------

        reference_samples = [
            s for s in samples
            if isinstance(s.get("reference"), str)
            and s["reference"].strip()
        ]

        context_reference_samples = [
            s for s in reference_samples
            if s["actual_contexts"]
        ]

        # ------------------------------------------
        # EXPERIMENT 3 — CONTEXT PRECISION
        # ------------------------------------------

        if status_cb:
            status_cb(
                "Experiment 3/6 — Context Precision"
            )

        inputs = [
            {
                "user_input": s["question"],
                "reference": s["reference"],
                "retrieved_contexts": s["actual_contexts"]
            }
            for s in context_reference_samples
        ]

        if context_reference_samples:

            results["context_precision"] = await _run_metric(
                "Context Precision",
                ContextPrecision(llm=judge_llm),
                context_reference_samples,
                inputs,
                status_cb
            )

        else:
            results["context_precision"] = pd.DataFrame(
                columns=["question", "context_precision"]
            )

        await _cooldown(
            COOLDOWN_STANDARD,
            "Context Precision",
            status_cb
        )

        # ------------------------------------------
        # EXPERIMENT 4 — CONTEXT RECALL
        # ------------------------------------------

        if status_cb:
            status_cb(
                "Experiment 4/6 — Context Recall"
            )

        inputs = [
            {
                "user_input": s["question"],
                "reference": s["reference"],
                "retrieved_contexts": s["actual_contexts"]
            }
            for s in context_reference_samples
        ]

        if context_reference_samples:

            results["context_recall"] = await _run_metric(
                "Context Recall",
                ContextRecall(llm=judge_llm),
                context_reference_samples,
                inputs,
                status_cb
            )

        else:
            results["context_recall"] = pd.DataFrame(
                columns=["question", "context_recall"]
            )

        await _cooldown(
            COOLDOWN_STANDARD,
            "Context Recall",
            status_cb
        )

        # ------------------------------------------
        # EXPERIMENT 5 — ANSWER CORRECTNESS
        # ------------------------------------------

        if status_cb:
            status_cb(
                "Experiment 5/6 — Answer Correctness"
            )

        inputs = [
            {
                "user_input": s["question"],
                "response": s["actual_response"],
                "reference": s["reference"]
            }
            for s in reference_samples
        ]

        if reference_samples:

            results["answer_correctness"] = await _run_metric(
                "Answer Correctness",
                AnswerCorrectness(
                    llm=judge_llm,
                    embeddings=ragas_embeddings
                ),
                reference_samples,
                inputs,
                status_cb
            )

        else:
            results["answer_correctness"] = pd.DataFrame(
                columns=["question", "answer_correctness"]
            )

        await _cooldown(
            COOLDOWN_STANDARD,
            "Answer Correctness",
            status_cb
        )

        # ------------------------------------------
        # EXPERIMENT 6 — TOOL CORRECTNESS
        # ------------------------------------------

        if status_cb:
            status_cb(
                "Experiment 6/6 — Tool Correctness (No LLM)"
            )

        tool_rows = []

        for sample in samples:

            called = set(
                sample.get("actual_tools_called") or []
            )

            expected = set(
                sample.get("expected_tools") or []
            )

            union = len(called | expected)

            intersection = len(called & expected)

            score = (
                intersection / union
                if union > 0
                else 0.0
            )

            tool_rows.append({
                "question": sample["question"][:65],
                "expected_tools": list(expected),
                "actual_tools_called": list(called),
                "tool_correctness": round(score, 3)
            })

        results["tool_correctness"] = pd.DataFrame(
            tool_rows
        )

        logfire.info(
            "Tool Correctness completed",
            average=round(
                results["tool_correctness"][
                    "tool_correctness"
                ].mean(),
                3
            )
        )

        if status_cb:
            status_cb(
                "All 6 evaluation experiments completed!"
            )

    return results

# ==================================================
# SAVE RESULTS
# ==================================================

def save_metric_results(
    results: dict,
    output_dir: str
):

    """
    Save each metric separately as CSV.
    Also create a combined evaluation report.
    """

    os.makedirs(
        output_dir,
        exist_ok=True
    )

    summary = []

    for metric_name, df in results.items():

        # Save individual metric
        output_path = os.path.join(
            output_dir,
            f"{metric_name}.csv"
        )

        df.to_csv(
            output_path,
            index=False,
            encoding="utf-8-sig"
        )

        metric_column = metric_name

        if metric_column in df.columns:

            valid = df[metric_column].dropna()

            average = (
                round(valid.mean(), 3)
                if not valid.empty
                else None
            )

        else:
            average = None

        summary.append({
            "metric": metric_name,
            "average_score": average,
            "evaluated_samples": (
                int(df[metric_column].notna().sum())
                if metric_column in df.columns
                else len(df)
            )
        })

    summary_df = pd.DataFrame(summary)

    summary_path = os.path.join(
        output_dir,
        "evaluation_summary.csv"
    )

    summary_df.to_csv(
        summary_path,
        index=False,
        encoding="utf-8-sig"
    )

    print("\n========== PHASE 2 SUMMARY ==========")

    print(summary_df.to_string(index=False))

    print(f"\nResults saved in: {output_dir}")

    return summary_df

# ==================================================
# MAIN EXECUTION
# ==================================================

if __name__ == "__main__":

    import json

    print("\nStarting Phase 2 — RAGAS Evaluation")

    # Load Phase 1 output
    base_dir = os.path.dirname(
        os.path.abspath(__file__)
    )

    input_path = os.path.join(
        base_dir,
        "phase_1_results.json"
    )

    if not os.path.exists(input_path):
        raise FileNotFoundError(
            f"Phase 1 results not found: {input_path}"
        )

    with open(
        input_path,
        "r",
        encoding="utf-8"
    ) as f:

        golden_dataset = json.load(f)

    def status_callback(message):

        print(f"\n{message}")

    # Run asynchronous evaluation
    results = asyncio.run(
        run_all_metrics(
            golden_dataset,
            status_cb=status_callback
        )
    )

    # Save results
    output_dir = os.path.join(
        base_dir,
        "phase_2_results"
    )

    summary = save_metric_results(
        results,
        output_dir
    )

    print("\nPhase 2 evaluation completed.")