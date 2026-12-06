"""Подготовка парных заданий и замороженных частей эксперимента."""

import ast
import json
import re
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import pandas as pd
import tiktoken

from scripts.eda import LANGUAGES, digest, load_tasks, merge_groups, mgsm_target, normalize
from scripts.fetch_data import ROOT, read_lock, read_snapshot_text
from scripts.hw3_grade import PythonGrader

RAW = ROOT / "data/raw"
WASM = RAW / "python-3.12.0.wasm"
SEED = 42
PROFILE_SIZE, VALIDATION_SIZE, TEST_SIZE = 120, 80, 40
EXTERNAL_GROUPS = 32
EXCLUDED_SUBJECTS = {
    "abstract_algebra",
    "college_mathematics",
    "elementary_mathematics",
    "high_school_mathematics",
    "computer_security",
    "security_studies",
    "virology",
}
INSTRUCTIONS = {
    ("math", "en"): "Give only the number, without units or a thousands separator.",
    ("math", "ru"): "Укажите только число, без единиц измерения и разделителя тысяч.",
    ("general", "en"): "Reply with only the option number: 1, 2, 3 or 4.",
    ("general", "ru"): "Укажите только номер варианта: 1, 2, 3 или 4.",
    ("python", "en"): "Write the complete Python function. Return only Python code.",
    ("python", "ru"): "Напишите функцию на Python целиком. В ответе приведите только код.",
}


def task(source: str, domain: str, language: str, key: str, prompt: str, target="", **extra):
    pair = f"{source}:{key}"
    return dict(
        source=source,
        domain=domain,
        language=language,
        task_id=f"{pair}:{language}",
        group_id=pair,
        pair_id=pair,
        prompt=prompt,
        target=str(target),
        **extra,
    )


def math_pairs():
    frames = {lang: pd.read_parquet(RAW / f"gsm8k-{lang}.parquet") for lang in LANGUAGES}
    for key, row in frames["en"].iterrows():
        if key not in frames["ru"].index:
            raise ValueError(f"В русском снимке нет строки {key}")
        russian = frames["ru"].loc[key]
        target = mgsm_target(str(row.answer).rsplit("####", 1)[-1])
        same_number = target == mgsm_target(str(russian.answer).rsplit("####", 1)[-1])
        same_quantities = sorted(re.findall(r"\d+", row.question)) == sorted(
            re.findall(r"\d+", russian.question)
        )
        if target is not None and same_number and same_quantities:
            yield [
                task("GSM8K", "math", lang, key, view.question, target)
                for lang, view in (("en", row), ("ru", russian))
            ]


def general_pairs():
    frames = {
        lang: pd.read_parquet(RAW / f"mmlu-{lang}.parquet").set_index("sample_id")
        for lang in LANGUAGES
    }
    for key, row in frames["en"].iterrows():
        if row.subject in EXCLUDED_SUBJECTS or key not in frames["ru"].index:
            continue
        russian = frames["ru"].loc[key]
        if row.answer not in {"A", "B", "C", "D"} or row.answer != russian.answer:
            continue
        pair = []
        for lang, view in (("en", row), ("ru", russian)):
            options = [view[f"option_{letter}"] for letter in "abcd"]
            if any(not isinstance(option, str) or not option.strip() for option in options):
                break
            if len({normalize(option) for option in options}) != 4 or not view.question.strip():
                break
            prompt = (
                view.question
                + "\n\n"
                + "\n".join(f"{index}. {option}" for index, option in enumerate(options, 1))
            )
            pair.append(
                task("Global-MMLU", "general", lang, key, prompt, "ABCD".index(row.answer) + 1)
            )
        if len(pair) == 2:
            yield pair


def translate(prompts: list[str], archive: Path) -> list[str]:
    import ctranslate2
    from sentencepiece import SentencePieceProcessor

    # Пакет закреплён по SHA-256. Распаковываем только файлы модели и токенизатор.
    output = RAW / "argos"
    with ZipFile(archive) as package:
        for name in package.namelist():
            parts = Path(name).parts[1:]
            if not parts or ".." in parts or name.endswith("/"):
                continue
            if parts[0] == "model" or parts == ("sentencepiece.model",):
                target = output.joinpath(*parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(package.read(name))
    tokenizer = SentencePieceProcessor(model_file=str(output / "sentencepiece.model"))
    translator = ctranslate2.Translator(str(output / "model"), device="cpu", intra_threads=4)
    translations = translator.translate_batch(
        tokenizer.encode(prompts, out_type=str),
        beam_size=3,
        max_batch_size=16,
        max_decoding_length=128,
    )
    return [tokenizer.decode(item.hypotheses[0]) for item in translations]


def python_pairs(judge: PythonGrader, archive: Path):
    records = json.loads((RAW / "mbpp.json").read_text(encoding="utf-8"))
    candidates = []
    for row in records:
        prompt = re.sub(r"https?://\S+", "", row["prompt"]).strip()
        tests = "\n".join([*row["test_imports"], *row["test_list"]])
        try:
            functions = [
                node for node in ast.parse(row["code"]).body if isinstance(node, ast.FunctionDef)
            ]
            tests_ast = ast.parse(tests)
        except SyntaxError:
            continue
        names = {
            node.func.id
            for node in ast.walk(tests_ast)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        }
        checked = [function for function in functions if function.name in names]
        if (
            len(checked) != 1
            or not prompt
            or not any(isinstance(n, ast.Assert) for n in tests_ast.body)
        ):
            continue
        function = checked[0]
        if not judge.check(row["code"], tests, function.name):
            continue
        signature = f"\ndef {function.name}({ast.unparse(function.args)}):"
        candidates.append((row["task_id"], prompt, signature, tests, function.name))
    print(f"MBPP: эталон прошёл тесты в {len(candidates)} заданиях", flush=True)
    russian = translate([item[1] for item in candidates], archive)
    for (key, en, signature, tests, name), ru in zip(candidates, russian, strict=True):
        if not re.search(r"[а-яё]", ru, re.I) or sorted(re.findall(r"\d+", en)) != sorted(
            re.findall(r"\d+", ru)
        ):
            continue
        yield [
            task("MBPP", "python", lang, key, prompt + signature, entry_point=name, tests=tests)
            for lang, prompt in (("en", en), ("ru", ru))
        ]


def rank(key: str):
    return digest(f"hw3:{SEED}:{key}")


def split_pairs(pairs: list[list[dict]], external_prompts: set[str]):
    # Одинаковая формулировка с другими числами считается общим шаблоном.
    families = {}
    seen = set(external_prompts)
    for pair in sorted(pairs, key=lambda group: rank(group[0]["pair_id"])):
        normalized = [normalize(row["prompt"]) for row in pair]
        family = re.sub(r"\d+", "#", normalized[0])
        if family in families or any(prompt in seen for prompt in normalized):
            continue
        families[family] = pair
        seen.update(normalized)
    sizes = [("profile", PROFILE_SIZE), ("validation", VALIDATION_SIZE), ("test", TEST_SIZE)]
    required = sum(size for _, size in sizes)
    if len(families) < required:
        raise ValueError(f"Доступно {len(families)} групп, требуется {required}")
    ordered = list(families.values())
    start = 0
    for part, size in sizes:
        for pair in ordered[start : start + size]:
            for row in pair:
                yield dict(row, split=part)
        start += size


def external_tasks(judge: PythonGrader | None, domain: str):
    raw = load_tasks()
    merge_groups(raw)
    item = next(
        item for item in read_lock()["files"] if item["file"].endswith("HumanEval.jsonl.gz")
    )
    humaneval = {
        row["task_id"]: row for row in map(json.loads, read_snapshot_text(item).splitlines())
    }
    replaced = {row["pair_id"] for row in raw if row.get("upstream_revised", False)}
    by_source = defaultdict(lambda: defaultdict(list))
    for row in raw:
        if row["domain"] != domain:
            continue
        if not row["valid_target"] or row.get("duplicate_options") or row["pair_id"] in replaced:
            continue
        if row["source"] == "HumanEval":
            reference = humaneval[row["task_id"]]
            name = reference["entry_point"]
            tests = reference["test"] + f"\ncheck({name})"
            if not judge.check(reference["prompt"] + reference["canonical_solution"], tests, name):
                continue
            row.update(entry_point=name, tests=tests)
        by_source[row["source"]][row["group_id"]].append(row)
    result = []
    for groups in by_source.values():
        for key in sorted(groups, key=rank)[:EXTERNAL_GROUPS]:
            result.extend(
                dict(row, split="external", target=str(row["target"])) for row in groups[key]
            )
    return result, {normalize(row["prompt"]) for row in raw}


def prepare(archive: Path, domain: str):
    judge = PythonGrader(WASM) if domain == "python" else None
    external, excluded = external_tasks(judge, domain)
    pairs = {
        "math": math_pairs,
        "general": general_pairs,
        "python": lambda: python_pairs(judge, archive),
    }
    rows = [*external, *split_pairs(list(pairs[domain]()), excluded)]
    encoder = tiktoken.get_encoding("cl100k_base")
    groups, ids = {}, set()
    for row in rows:
        row["prompt"] = row["prompt"].replace("\r\n", "\n").replace("\r", "\n")
        row["input"] = row["prompt"] + "\n\n" + INSTRUCTIONS[row["domain"], row["language"]]
        row["tokens"] = len(encoder.encode_ordinary(row["input"]))
        if (
            row["task_id"] in ids
            or groups.setdefault(row["group_id"], row["split"]) != row["split"]
        ):
            raise ValueError(f"Дублирование или пересечение частей: {row['task_id']}")
        if not row["prompt"].strip() or row["tokens"] > 4096:
            raise ValueError(f"Пустое или слишком длинное условие: {row['task_id']}")
        ids.add(row["task_id"])
    return rows
