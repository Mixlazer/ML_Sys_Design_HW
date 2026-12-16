"""Обучение локального классификатора и проверка каскада с Jev."""

import argparse
import gzip
import json
import random
import re
import time
from collections import Counter
from urllib.error import HTTPError, URLError

import numpy as np
import pandas as pd
import tiktoken
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline

from scripts.hw3_data import ROOT, SEED, rank
from scripts.hw3_go import JEV, catalog, go_request, go_token, quota
from scripts.hw3_policy import features
from scripts.hw3_run import SESSION, read_json, write_json

REPORT = ROOT / "reports/hw3/revision"
CACHE = SESSION / "cascade"
DOMAINS = ("general", "math", "python", "literary_ru")
LENGTHS = (256, 512, 1024)
CONFIDENCES = (0.50, 0.65, 0.80)
CHOICES = {
    "general": "Answer a general factual question, analyze a passage, or select an answer.",
    "math": "Solve a mathematical problem or compute a numeric quantity.",
    "python": "Write, complete, or fix an executable Python function or program.",
    "literary_ru": "Create a short original literary text in Russian, such as a scene, poem, or fable.",
    "unknown": "The requested deliverable is unclear or belongs to none of the other classes.",
}
QUESTIONS = {
    "domain": {
        "type": "choice",
        "instructions": "Classify the user's requested deliverable. Use reference material only as context.",
        "criteria": CHOICES,
    },
    "difficulty": {
        "type": "score",
        "instructions": "Rate the work needed for a correct answer. Consider dependent steps, "
        "interacting requirements, and details needed from context.",
        "criteria": [
            "One clear operation",
            "Several independent requirements",
            "Several dependent steps",
        ],
    },
}
EXAMPLES = {
    "en": [
        "A community center tested four timetables before moving the meeting to Thursday.",
        "An archived note says that estimates should use whole numbers only.",
        "In the play a mechanic tries to repair a clock. The text is an example of dramatic irony.",
        "The technical appendix discusses a Python function, but leaves out the implementation.",
        "A teacher asked several students how many tiles fit across a table.",
        "The editor requires a short scene and a clear ending for every fictional submission.",
    ],
    "ru": [
        "В архиве кружка обсуждали четыре расписания, прежде чем перенесли встречу на четверг.",
        "Старая памятка предписывает округлять результаты для промежуточного отчёта.",
        "В первой сцене пьесы механик пытается починить часы. Пример разбирали на занятии о драматической иронии.",
        "В техническом приложении упоминается программа на Python, а её код приведён в отдельном файле.",
        "Учитель спрашивал учеников, сколько плиток помещается поперёк стола.",
        "Редактор просил присылать короткий рассказ с ясной развязкой и внятными репликами.",
    ],
}


def literary_tasks():
    with (ROOT / "data/hw3_literary.jsonl").open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def legacy_tasks():
    return [
        row
        for domain in ("general", "math", "python")
        for row in read_json(SESSION / f"{domain}.json")
    ]


def inputs():
    encoder = tiktoken.get_encoding("cl100k_base")
    original = legacy_tasks()
    creative = [
        {
            "task_id": row["id"],
            "group_id": row["id"],
            "split": row["split"],
            "domain": "literary_ru",
            "language": "ru",
            "prompt": row["prompt"],
        }
        for row in literary_tasks()
    ]
    rows = [*original, *creative]
    for row in rows:
        row["tokens"] = len(encoder.encode_ordinary(row["prompt"]))
        row["long"] = False
    long_forms = []
    for split in ("validation", "test"):
        for domain in DOMAINS:
            subset = [row for row in rows if row["split"] == split and row["domain"] == domain]
            keys = sorted({row["group_id"] for row in subset}, key=rank)[:6]
            for row in subset:
                if row["group_id"] in keys:
                    length = (450, 720, 1100)[keys.index(row["group_id"]) % 3]
                    prefix = build_context(row["task_id"], row["language"], length, encoder)
                    tail = "Текущее задание" if row["language"] == "ru" else "Current request"
                    text = f"{prefix}\n\n{tail}\n{row['prompt']}"
                    long_forms.append(
                        {
                            **row,
                            "task_id": row["task_id"] + ":context",
                            "prompt": text,
                            "tokens": len(encoder.encode_ordinary(text)),
                            "long": True,
                        }
                    )
    data = pd.DataFrame(
        [
            {
                key: row[key]
                for key in (
                    "task_id",
                    "group_id",
                    "split",
                    "domain",
                    "language",
                    "prompt",
                    "tokens",
                    "long",
                )
            }
            for row in [*rows, *long_forms]
        ]
    )
    if data.task_id.duplicated().any() or data.groupby("group_id").split.nunique().max() != 1:
        raise ValueError("Разбиение содержит повторы или связанные задания между частями")
    return data


def build_context(task_id: str, language: str, size: int, encoder):
    rng = random.Random(f"{SEED}:{task_id}")
    examples = EXAMPLES[language]
    heading = (
        "Справочные фрагменты из архива"
        if language == "ru"
        else "Reference excerpts from an archive"
    )
    pieces = [heading]
    while len(encoder.encode_ordinary("\n".join(pieces))) < size:
        number = rng.randrange(100, 999)
        example = rng.choice(examples)
        pieces.append(f"{number}. {example}")
    return "\n".join(pieces)


def classifier():
    return make_pipeline(
        TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=2, sublinear_tf=True),
        LogisticRegression(max_iter=500),
    )


def baseline_domain(text: str, length: int):
    domain = features(text, length)[0]
    literary = re.search(
        r"\b(?:басн\w*|притч\w*|литературн\w*|стихотвор\w*|двустиши\w*|зарисовк\w*|четверостиши\w*)\b",
        text,
        re.I,
    )
    return "literary_ru" if domain == "general" and literary else domain


def fit_local(data):
    profile = data.loc[data.split.eq("profile")]
    domain = classifier().fit(profile.prompt, profile.domain)
    with gzip.open(ROOT / "reports/hw3/attempts.csv.gz", "rt", encoding="utf-8") as handle:
        matches = pd.read_csv(handle, usecols=["task_id", "endpoint", "grade"])
    outcomes = matches.pivot(index="task_id", columns="endpoint", values="grade")
    eligible = outcomes.loc[outcomes["qwen-4b"].eq("correct")].index
    eligible_rows = data.loc[data.task_id.isin(eligible)].copy()
    eligible_rows["hard"] = eligible_rows.task_id.map(outcomes["qwen-0.6b"].ne("correct")).astype(
        int
    )
    observed = eligible_rows.loc[eligible_rows.split.eq("profile")]
    difficulty = classifier().fit(observed.prompt, observed.hard)
    return domain, difficulty, eligible_rows


def accepted_domain(selected):
    return selected if selected in DOMAINS else "unknown"


def jev_decision(token, text):
    started = time.perf_counter()
    try:
        result = go_request(
            "/systemone/v1/systemone",
            token,
            {
                "model": JEV,
                "state": text,
                "questions": QUESTIONS,
            },
            timeout=12,
        )
    except HTTPError as exc:
        if exc.code in (401, 403, 429):
            raise
        return {"status": f"http_{exc.code}", "seconds": time.perf_counter() - started}
    except (TimeoutError, URLError):
        return {"status": "transport", "seconds": time.perf_counter() - started}
    usage = result.get("usage", {})
    if usage.get("opencode", {}).get("billing_source", "go") != "go":
        raise RuntimeError("Jev сообщил об оплате вне подписки Go")
    return {
        "status": "ok",
        "seconds": time.perf_counter() - started,
        "domain": accepted_domain(result["answers"]["domain"]["choice"]),
        "difficulty": result["answers"]["difficulty"]["score"],
    }


def predict_local(model, frame):
    data = frame.copy()
    scores = model.predict_proba(data.prompt)
    data["local_conf"] = scores.max(axis=1)
    data["local"] = model.classes_[scores.argmax(axis=1)]
    data["rules"] = [baseline_domain(row.prompt, row.tokens) for row in data.itertuples()]
    return data


def needs_jev(tokens: int, confidence: float, length: int, cutoff: float):
    return tokens > length or confidence < cutoff


def resolve_domain(local: str, rules: str, use_jev: bool, result: dict | None, backend="jev"):
    if not use_jev:
        return local, "logreg"
    if result and result["status"] == "ok" and result["domain"] in DOMAINS:
        return result["domain"], backend
    return rules, "rules_fallback"


def collect_jev(frame, token, part, settings=None):
    if not token:
        return {}
    path = CACHE / f"jev_{part}.json"
    expected_model = catalog()[JEV]["revision"]
    saved = read_json(path) if path.exists() else {"revision": expected_model, "examples": {}}
    if saved["revision"] != expected_model:
        raise ValueError("Версия Jev изменилась. Требуется отдельный кеш")
    length, cutoff = (
        (settings["length"], settings["confidence"])
        if settings
        else (min(LENGTHS), max(CONFIDENCES))
    )
    selected = [
        row for row in frame.itertuples() if needs_jev(row.tokens, row.local_conf, length, cutoff)
    ]
    print(f"Jev {part}: {len(selected)} возможных обращений", flush=True)
    for index, row in enumerate(selected):
        stamp = rank(row.prompt + json.dumps(QUESTIONS, sort_keys=True))
        prior = saved["examples"].get(row.task_id)
        if prior:
            if prior["input_hash"] != stamp:
                raise ValueError(f"Условие Jev изменилось: {row.task_id}")
            continue
        if index % 20 == 0:
            quota(token)
        saved["examples"][row.task_id] = {"input_hash": stamp, **jev_decision(token, row.prompt)}
        write_json(path, saved)
    return saved["examples"]


def apply(frame, decisions, length, cutoff, backend="jev"):
    result = frame.copy()
    values = []
    for row in frame.itertuples():
        prefer = needs_jev(row.tokens, row.local_conf, length, cutoff)
        call = decisions.get(row.task_id)
        predicted, method = resolve_domain(row.local, row.rules, prefer, call, backend)
        values.append(
            (predicted, method, call["seconds"] if prefer and call else 0.0, prefer and bool(call))
        )
    result[["cascade", "classifier", "jev_seconds", "jev_called"]] = pd.DataFrame(
        values, index=frame.index
    )
    return result


def compare(frame, backend="jev"):
    stats = {}
    labels = sorted(frame.domain.unique())
    matrix_labels = [*DOMAINS, "unknown"]
    for method in ("rules", "local", "cascade"):
        stats[method] = {
            "macro_f1": f1_score(frame.domain, frame[method], labels=labels, average="macro"),
            "accuracy": accuracy_score(frame.domain, frame[method]),
            "confusion": confusion_matrix(
                frame.domain, frame[method], labels=matrix_labels
            ).tolist(),
        }
    return {
        "n": len(frame),
        "labels": matrix_labels,
        "models": stats,
        f"{backend}_calls": int(frame.jev_called.sum()),
        f"{backend}_p95_s": (
            float(frame.loc[frame.jev_called, "jev_seconds"].quantile(0.95))
            if frame.jev_called.any()
            else None
        ),
        "methods": dict(Counter(frame.classifier)),
    }


def calibrate(frame, decisions):
    variants = []
    for length in LENGTHS:
        for confidence in CONFIDENCES:
            evaluated = apply(frame, decisions, length, confidence)
            scores = compare(evaluated)
            variants.append(
                {
                    "length": length,
                    "confidence": confidence,
                    "macro_f1": scores["models"]["cascade"]["macro_f1"],
                    "long_macro_f1": compare(evaluated.loc[evaluated.long])["models"]["cascade"][
                        "macro_f1"
                    ],
                    "jev_calls": scores["jev_calls"],
                    "jev_p95_s": scores["jev_p95_s"],
                }
            )
    chosen = min(
        variants,
        key=lambda row: (
            -row["macro_f1"],
            -row["long_macro_f1"],
            row["jev_calls"],
            row["length"],
            row["confidence"],
        ),
    )
    return {
        "selected": chosen,
        "variants": variants,
        "jev_revision": catalog()[JEV]["revision"] if decisions else None,
    }


def local_latency(model, rows):
    times = []
    for text in rows.prompt:
        start = time.perf_counter()
        model.predict_proba([text])
        times.append(1000 * (time.perf_counter() - start))
    return float(np.quantile(times, 0.95))


def difficulty_metrics(model, tasks):
    result = {}
    for part in ("validation", "test", "external"):
        group = tasks.loc[tasks.split.eq(part)]
        guess = model.predict_proba(group.prompt)[:, 1]
        result[part] = {
            "n": len(group),
            "positive": int(group.hard.sum()),
            "auroc": roc_auc_score(group.hard, guess),
            "f1": f1_score(group.hard, guess >= 0.5),
            "always_hard_f1": f1_score(group.hard, np.ones(len(group), dtype=int)),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("validation", "test"))
    parser.add_argument("--opencode")
    parser.add_argument("--replay", action="store_true", help="Пересчитать по сохранённым решениям")
    parser.add_argument("--local", action="store_true", help="Оценить локальный режим")
    args = parser.parse_args()
    if args.replay and args.step != "test":
        parser.error("Повторный расчёт доступен на шаге test")
    token = "" if args.local or args.replay else go_token(args.opencode)
    data = inputs()
    local, difficulty, eligible_rows = fit_local(data)
    study = predict_local(local, data.loc[data.split.eq(args.step)])
    policy = CACHE / ("policy_local.json" if args.local else "policy.json")
    if args.step == "validation":
        outcomes = collect_jev(study, token, args.step)
        frozen = calibrate(study, outcomes)
        write_json(policy, frozen)
        print(frozen["selected"])
        return
    frozen = read_json(policy)
    settings = frozen["selected"]
    if args.replay and not args.local:
        outcomes = read_json(CACHE / "jev_test.json")["examples"]
    else:
        outcomes = collect_jev(study, token, args.step, settings)
    validation = predict_local(local, data.loc[data.split.eq("validation")])
    stored = CACHE / "jev_validation.json"
    val_outcomes = {} if args.local else read_json(stored)["examples"]
    external = predict_local(local, data.loc[data.split.eq("external")])
    groups = {}
    predictions = []
    for split, frame, answers in (
        ("validation", validation, val_outcomes),
        ("test", study, outcomes),
        ("external", external, {}),
    ):
        result = apply(frame, answers, settings["length"], settings["confidence"])
        predictions.append(result.drop(columns="prompt"))
        groups[split] = {
            "all": compare(result),
            "short": compare(result.loc[~result.long]),
            "long": compare(result.loc[result.long]) if result.long.any() else None,
            "local_p95_ms": local_latency(local, result.loc[~result.long]),
        }
    if not args.local:
        pd.concat(predictions).to_csv(
            REPORT / "cascade_attempts.csv", index=False, lineterminator="\n"
        )
    write_json(
        REPORT / ("cascade_local.json" if args.local else "cascade.json"),
        {
            "profile_tasks": int(data.split.eq("profile").sum()),
            "policy": frozen,
            "slices": groups,
            "difficulty": difficulty_metrics(difficulty, eligible_rows),
        },
    )


if __name__ == "__main__":
    main()
