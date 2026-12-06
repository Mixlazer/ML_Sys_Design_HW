"""Локальная проверка FRIDA-Decisions V2 1.8B как второй ступени каскада."""

import argparse
import hashlib
import time
from pathlib import Path

import pandas as pd

from scripts.hw3_cascade import (
    CACHE,
    QUESTIONS,
    REPORT,
    accepted_domain,
    apply,
    compare,
    fit_local,
    inputs,
    needs_jev,
    predict_local,
)
from scripts.hw3_data import rank
from scripts.hw3_run import read_json, write_json

MODEL_ID = "ai-forever/FRIDA-Decisions-V2-1.8B"
REVISION = "30dc5a7fe217d9b11a61866059c0d059ecb7cd38"
SHA256 = {
    "configuration_frida_v2.py": "c2f86b1ac0753aed38bac8e9bffaaf90cde4643dbb94984ae98c09c3862139ef",
    "decision_confidence.py": "65dbdb76d788b3dcac2e1bba93d27fa0e4efe9b58e8d9fc8dabda9cd81c5777d",
    "decision_images.py": "ae175f99441566219d7b6391861b029a9e3b1ba3a318b2850df5888194cbeba5",
    "decision_limits.py": "400491fb66ee999789ad9b2227b7ee1de594dd2078a5c4e2381164d13ee83b46",
    "decision_prefix.py": "8c0d1a50de1350bddc1a55aa90cd1945f1edacee4755c4d304fa59894605ac33",
    "modeling_frida_v2.py": "a538055cc38a550e6298275ae41f4c9b3f6393a2b108f95ed7f312cdb8d0dbb6",
    "weights/weights-00001-of-00001.safetensors": "6a34b5290739e9b2dd000773b82a460a78bc4e91d5c2962c38f3c7310e395a2a",
}


def verify_snapshot(path: Path):
    for name, expected in SHA256.items():
        with (path / name).open("rb") as stream:
            observed = hashlib.file_digest(stream, "sha256").hexdigest()
        if observed != expected:
            raise ValueError(f"Контрольная сумма FRIDA не совпадает: {name}")
    extras = {str(file.relative_to(path).as_posix()) for file in path.rglob("*.py")} - set(SHA256)
    if extras:
        raise ValueError("В снимке FRIDA есть непроверенный код")


def measure(decide, sync, frame, selected, path):
    length, cutoff = selected["length"], selected["confidence"]
    chosen = [
        row for row in frame.itertuples() if needs_jev(row.tokens, row.local_conf, length, cutoff)
    ]
    progress = read_json(path) if path.exists() else {}
    for index, row in enumerate(chosen, 1):
        key = rank(row.prompt)
        if row.task_id in progress:
            if progress[row.task_id]["hash"] != key:
                raise ValueError(f"Текст задания изменился: {row.task_id}")
            continue
        sync()
        start = time.perf_counter()
        answers = decide({"state": row.prompt, "questions": QUESTIONS})
        sync()
        progress[row.task_id] = {
            "hash": key,
            "seconds": time.perf_counter() - start,
            "status": "ok",
            "domain": accepted_domain(answers["domain"]["choice"]),
            "difficulty": answers["difficulty"]["score"],
        }
        write_json(path, progress)
        if index % 8 == 0 or index == len(chosen):
            print(f"{frame.split.iloc[0]}: {index}/{len(chosen)}", flush=True)
    return apply(frame, progress, length, cutoff, backend="frida")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    verify_snapshot(args.model_dir)
    import torch
    import transformers
    from transformers import pipeline

    if args.device == "cpu":
        torch.set_num_threads(6)

    def sync():
        if args.device == "cuda":
            torch.cuda.synchronize()

    decide = pipeline(
        "decision",
        model=str(args.model_dir.resolve()),
        trust_remote_code=True,
        dtype="auto",
        device=0 if args.device == "cuda" else -1,
        model_kwargs={"use_safetensors": True},
    )
    warmup = decide({"state": "Сколько будет два плюс два?", "questions": QUESTIONS})
    if warmup["domain"]["choice"] not in {*QUESTIONS["domain"]["criteria"]}:
        raise RuntimeError("Не удалось прогреть FRIDA")
    print("FRIDA загружена, формат решения проверен.", flush=True)

    data = inputs()
    local, _, _ = fit_local(data)
    policy = read_json(CACHE / "policy.json")["selected"]
    meta = {
        "model": MODEL_ID,
        "revision": REVISION,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "device": torch.cuda.get_device_name(0) if args.device == "cuda" else "CPU, 6 потоков",
        "threshold": {key: policy[key] for key in ("length", "confidence")},
    }
    location = CACHE / f"frida_{args.device}_manifest.json"
    if location.exists() and read_json(location) != meta:
        raise ValueError("Конфигурация FRIDA изменилась. Нужен отдельный кеш")
    write_json(location, meta)
    by_split, rows = {}, []
    for split in ("validation", "test"):
        subset = predict_local(local, data.loc[data.split.eq(split)])
        measured = measure(
            decide, sync, subset, policy, CACHE / f"frida_{args.device}_{split}.json"
        )
        by_split[split] = {
            name: compare(frame, backend="frida")
            for name, frame in (
                ("all", measured),
                ("long", measured.loc[measured.long]),
                ("short", measured.loc[~measured.long]),
            )
        }
        rows.append(measured.drop(columns="prompt"))
    pd.concat(rows).rename(
        columns={"jev_seconds": "frida_seconds", "jev_called": "frida_called"}
    ).to_csv(REPORT / "frida_attempts.csv", index=False, lineterminator="\n")
    write_json(REPORT / "frida.json", {"manifest": meta, "slices": by_split})


if __name__ == "__main__":
    main()
