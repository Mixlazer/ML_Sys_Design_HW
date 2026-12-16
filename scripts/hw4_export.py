"""Экспорт локальной ступени из ДЗ №3 без сериализации исполняемого кода."""

import gzip
import json

import numpy as np
from threadpoolctl import threadpool_limits

from scripts.hw3_cascade import ROOT, classifier, legacy_tasks, literary_tasks


def main():
    rows = [
        r
        for r in legacy_tasks() + [dict(x, domain="literary_ru") for x in literary_tasks()]
        if r["split"] == "profile"
    ]
    with threadpool_limits(limits=1):
        vectorizer, model = classifier().fit(
            [r["prompt"] for r in rows], [r["domain"] for r in rows]
        )
    weights = np.column_stack((vectorizer.idf_, model.coef_.T))
    data = {
        "classes": model.classes_.tolist(),
        "bias": model.intercept_.tolist(),
        "weights": dict(
            zip(
                vectorizer.get_feature_names_out().tolist(),
                np.rint(weights * 10000).astype(int).tolist(),
                strict=True,
            )
        ),
    }
    encoded = json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode()
    path = ROOT / "reports/hw4/domain.json.gz"
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(gzip.compress(encoded, mtime=0))
    print(len(rows), len(weights), path.stat().st_size)


if __name__ == "__main__":
    main()
