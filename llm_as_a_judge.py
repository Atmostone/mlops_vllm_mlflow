import io
import os
import sys
import warnings

import mlflow
import pandas as pd
import requests
from dotenv import load_dotenv
from mlflow.metrics.genai import EvaluationExample, make_genai_metric
from openai import OpenAI

load_dotenv()

# --- Обход UnicodeEncodeError для emoji в cp1251-консоли Windows ---
if sys.stdout.encoding and sys.stdout.encoding.lower().startswith("cp"):
    sys.stdout = io.TextIOWrapper(
        sys.stdout.buffer, encoding="utf-8", errors="replace", line_buffering=True
    )

# --- Инфраструктура ---
mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
mlflow.set_experiment("judge-make-genai-metric")

CANDIDATE_BASE_URL = os.getenv("CANDIDATE_BASE_URL", "http://127.0.0.1:8000/v1")
CANDIDATE_MODEL = os.getenv("CANDIDATE_MODEL", "Qwen/Qwen3-4B-AWQ")

os.environ.setdefault("OPENAI_API_KEY", os.getenv("LOCAL_OPENAI_API_KEY", "EMPTY"))
JUDGE_MODEL = os.getenv("JUDGE_MODEL", f"openai:/{CANDIDATE_MODEL}")
JUDGE_PROXY_URL = os.getenv("JUDGE_PROXY_URL", f"{CANDIDATE_BASE_URL}/chat/completions")

# Включаем автотрейсинг OpenAI-вызовов — данные появятся во вкладке GenAI в MLflow
mlflow.openai.autolog()


def ask_candidate_via_requests(question: str) -> str:
    """Запрос к модели-кандидату через requests (HTTP)."""
    resp = requests.post(
        f"{CANDIDATE_BASE_URL}/chat/completions",
        json={
            "model": CANDIDATE_MODEL,
            "messages": [{"role": "user", "content": question}],
            "temperature": 0.0,
            "max_tokens": 512,
            "chat_template_kwargs": {"enable_thinking": False},
        },
        timeout=120,
    )
    resp.raise_for_status()
    msg = resp.json()["choices"][0]["message"]
    return (msg.get("content") or msg.get("reasoning") or "").strip()


def smoke_openai_client(question: str) -> str:
    """Запрос к модели-кандидату через OpenAI-клиент."""
    client = OpenAI(
        base_url=CANDIDATE_BASE_URL,
        api_key=os.getenv("LOCAL_OPENAI_API_KEY", "EMPTY"),
    )
    resp = client.chat.completions.create(
        model=CANDIDATE_MODEL,
        messages=[{"role": "user", "content": question}],
        temperature=0.0,
        max_tokens=512,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    return (resp.choices[0].message.content or "").strip()


def main() -> None:
    # 1) Явный вызов через OpenAI-клиент (требование задания)
    probe = "What is the capital of Germany?"
    probe_answer = smoke_openai_client(probe)
    print(f"[openai-client] Q: {probe} | A: {probe_answer}")

    # 2) Ответы модели-кандидата через обычные HTTP-запросы
    eval_rows = [
        # --- Простые (модель скорее всего справится) ---
        {"question": "What is the capital of France?", "target": "Paris"},
        {"question": "2+2=? Answer with one number.", "target": "4"},
        {"question": "Who wrote Romeo and Juliet?", "target": "William Shakespeare"},
        {"question": "Translate to English: 'доброе утро'.", "target": "good morning"},
        # --- Многошаговое рассуждение / арифметика ---
        {
            "question": "A train travels 60 km/h for 2.5 hours, then 80 km/h for 1.5 hours. What is the total distance in km? Answer with one number.",
            "target": "270",
        },
        {
            "question": "If you buy 3 items at $7.85 each and pay with a $50 bill, how much change do you get? Answer in dollars with two decimals.",
            "target": "26.45",
        },
        # --- Логика / ловушки ---
        {
            "question": "A farmer has 17 sheep. All but 9 die. How many sheep are left? Answer with one number.",
            "target": "9",
        },
        {
            "question": "Which weighs more: a kilogram of steel or a kilogram of feathers? Answer in one word.",
            "target": "neither (they weigh the same / equal)",
        },
        # --- Знания с нюансами ---
        {
            "question": "What is the smallest prime number? Answer with one number.",
            "target": "2",
        },
        {
            "question": "In what year did the Berlin Wall fall? Answer with the year only.",
            "target": "1989",
        },
        # --- Пространственное / абстрактное мышление ---
        {
            "question": "How many times does the letter 'r' appear in the word 'strawberry'? Answer with one number.",
            "target": "3",
        },
        {
            "question": "I have a brother. My brother has a brother. How many brothers are there in total? Answer with one number.",
            "target": "2",
        },
        # --- Обратная логика / подвох ---
        {
            "question": "If it takes 5 machines 5 minutes to make 5 widgets, how many minutes would it take 100 machines to make 100 widgets? Answer with one number.",
            "target": "5",
        },
        {
            "question": "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much does the ball cost in dollars? Answer with two decimals.",
            "target": "0.05",
        },
        # --- Порядок / позиционная логика ---
        {
            "question": "If you overtake the person in 2nd place in a race, what place are you in now? Answer with a number.",
            "target": "2",
        },
        {
            "question": "How many times can you subtract 5 from 25? Answer with one number.",
            "target": "1",
        },
    ]

    for row in eval_rows:
        row["prediction"] = ask_candidate_via_requests(row["question"])
        print(f"[requests] Q: {row['question']} | A: {row['prediction']}")

    eval_df = pd.DataFrame(
        {
            "inputs": [r["question"] for r in eval_rows],
            "predictions": [r["prediction"] for r in eval_rows],
            "targets": [r["target"] for r in eval_rows],
        }
    )

    # 3) Кастомная метрика LLM-as-a-Judge (make_genai_metric)
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r".*make_genai_metric.*deprecated.*",
            category=FutureWarning,
        )
        answer_correctness = make_genai_metric(
            name="answer_correctness_custom",
            definition=(
                "How semantically and factually correct the answer is "
                "compared to the reference answer."
            ),
            grading_prompt=(
                "Score answer correctness from 1 to 5 using targets as reference. "
                "5 = fully correct, 4 = mostly correct with minor issue, "
                "3 = partially correct, 2 = mostly wrong, 1 = fully wrong."
            ),
            examples=[
                EvaluationExample(
                    input="What is the capital of France?",
                    output="Paris.",
                    score=5,
                    justification="Exact and correct.",
                    grading_context={"targets": "Paris"},
                ),
                EvaluationExample(
                    input="2+2=? Answer with one number.",
                    output="5",
                    score=1,
                    justification="Incorrect numeric result.",
                    grading_context={"targets": "4"},
                ),
            ],
            model=JUDGE_MODEL,
            grading_context_columns=["targets"],
            parameters={"temperature": 0.0, "max_tokens": 2048},
            aggregations=["mean", "variance", "p90"],
            proxy_url=JUDGE_PROXY_URL,
        )

    with mlflow.start_run(run_name="vllm-make-genai-metric"):
        result = mlflow.models.evaluate(
            data=eval_df,
            predictions="predictions",
            targets="targets",
            extra_metrics=[answer_correctness],
        )

    # ── 4. Вывод и анализ результатов ──────────────────────────────────
    custom_metrics = {
        k: v for k, v in result.metrics.items() if "answer_correctness_custom" in k
    }
    print("\n=== CUSTOM METRICS ===")
    for k, v in custom_metrics.items():
        print(f"  {k}: {v}")

    table = result.tables["eval_results_table"]
    score_col = "answer_correctness_custom/v1/score"
    just_col = "answer_correctness_custom/v1/justification"

    print("\n=== EVAL RESULTS ===")
    for i, row in table.iterrows():
        score = row.get(score_col, "N/A")
        justification = row.get(just_col, "")
        pred = str(row.get("predictions", ""))[:100]
        target = row.get("targets", "")
        print(f"\n  [{i}] score={score}")
        print(f"      Q: {row['inputs'][:80]}")
        print(f"      A: {pred}")
        print(f"      T: {target}")
        print(f"      J: {str(justification)[:140]}")

    # ── 5. Анализ ──
    # Метрика: judge (Qwen3-4B) получает grading-промпт со шкалой 1-5 и
    # few-shot примерами, сравнивает ответ кандидата с эталоном.
    # Кандидат: факты и арифметика — стабильно; логические ловушки — слабость.
    # Judge: на простых примерах адекватен, на сложных — nan или ошибки оценки.
    scores = table[score_col].dropna()
    total = len(table)
    scored = len(scores)
    failed = total - scored
    correct = (scores == 5).sum()
    wrong = (scores < 5).sum()

    print("\n=== ANALYSIS ===")
    print(f"  Total questions:  {total}")
    print(f"  Scored by judge:  {scored}/{total} (judge returned nan for {failed})")
    print(f"  Fully correct:    {int(correct)}/{scored} (score=5)")
    print(f"  With errors:      {int(wrong)}/{scored} (score<5)")
    if scored > 0:
        print(f"  Mean score:       {scores.mean():.2f}")
        print(f"  Min score:        {scores.min():.0f}")


if __name__ == "__main__":
    main()
