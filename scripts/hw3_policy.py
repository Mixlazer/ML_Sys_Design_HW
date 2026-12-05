"""Оценка парных потерь и выбор кандидата по профилям качества."""

import re

import numpy as np
import pandas as pd

from scripts.hw3_run import DEADLINE, MODELS, SEED

STRATEGIES = ("B0", "B1", "MVP")
MARGINS = (0.0, 0.02, 0.05)
MIN_GROUPS = 100
MIN_DISCORDANT = 10
BOOTSTRAPS = 10_000


def features(text: str, tokens: int, declared_domain=None):
    choices = all(re.search(rf"^{index}\.\s+\S", text, re.M) for index in range(1, 5))
    code = bool(re.search(r"\b(?:python|питон)\b|^\s*def\s+\w+\s*\(", text, re.M | re.I))
    math = bool(
        re.search(
            r"\b(?:how (?:many|much|long|far|old)|what (?:is the (?:total|cost|average|difference)|percentage|fraction)|сколько|вычисл[иь]\w*|процент\w*)\b",
            text,
            re.I,
        )
    )
    if declared_domain in {"general", "math", "python"}:
        domain = declared_domain
    elif choices:
        domain = "general"
    elif code and math:
        domain = "unknown"
    else:
        domain = "python" if code else "math" if math else "general"

    prose = re.sub(r"(?m)^\s*(?:from |import |def |>>>).*", "", text)
    explicit = re.search(
        r"(?:answer|respond) in (russian|english)\b|(?:ответьте|ответ) на (русском|английском)\b",
        prose,
        re.I,
    )
    prose = re.sub(r"\bpython\b", "", prose, flags=re.I)
    latin = len(re.findall(r"[a-z]", prose, re.I))
    cyrillic = len(re.findall(r"[а-яё]", prose, re.I))
    total = latin + cyrillic
    if explicit:
        language = "ru" if explicit.group(0).lower().endswith(("russian", "русском")) else "en"
    elif total and cyrillic / total >= 0.8:
        language = "ru"
    elif total and latin / total >= 0.8:
        language = "en"
    else:
        language = "unknown"
    requirements = len(re.findall(r"(?m)^\s*(?:[-*]\s+|\d+[.)]\s+)\S", text))
    return domain, language, tokens >= 1024 or (not choices and requirements >= 2)


def views(frame: pd.DataFrame, mode: str):
    result = frame.copy()
    result["routed_domain"] = result.domain if mode == "declared" else result.pred_domain
    result["routed_lang"] = "*" if mode == "no_language" else result.pred_lang
    result["bucket"] = np.where(result.complex, "complex", "simple") if mode == "complex" else "all"
    return result


def clustered(frame: pd.DataFrame, value: str, return_samples=False):
    """Сохраняет переводы вместе, пересчитывает равновесное среднее по срезам."""
    rng = np.random.default_rng(SEED)
    values = np.zeros(BOOTSTRAPS)
    cells = 0
    for _, domain in frame.groupby("domain", sort=True):
        totals = domain.pivot_table(
            index="group_id", columns="language", values=value, aggfunc="sum", fill_value=0
        ).to_numpy()
        counts = domain.groupby(["group_id", "language"]).size().unstack(fill_value=0).to_numpy()
        n = len(totals)
        if n < 2:
            return None
        weights = rng.multinomial(n, np.full(n, 1 / n), size=BOOTSTRAPS)
        with np.errstate(divide="ignore", invalid="ignore"):
            values += ((weights @ totals) / (weights @ counts)).sum(axis=1)
        cells += totals.shape[1]
    samples = values[np.isfinite(values)] / cells
    if len(samples) < BOOTSTRAPS * 0.95:
        return None
    if return_samples:
        return samples
    return float(np.quantile(samples, 0.95))


def profile_upper(block: pd.DataFrame, delta: pd.Series) -> float:
    paired = block.assign(loss=delta).groupby("group_id").loss.agg(["sum", "size"])
    n = len(paired)
    weights = np.random.default_rng(SEED).multinomial(n, np.full(n, 1 / n), size=BOOTSTRAPS)
    values = (weights @ paired["sum"].to_numpy()) / (weights @ paired["size"].to_numpy())
    return float(np.quantile(values, 0.95))


def profile_table(frame: pd.DataFrame, baseline: str, mode: str):
    data = views(frame, mode)
    groups = ["routed_domain", "routed_lang", "bucket"]
    subsets = list(data.groupby(groups))
    if mode == "complex":
        subsets.extend(
            ((dom, lang, "all"), block) for (dom, lang), block in data.groupby(groups[:2])
        )
    rows = []
    for (domain, lang, bucket), block in subsets:
        if "unknown" in (domain, lang):
            continue
        for model in MODELS:
            if model == baseline:
                continue
            delta = block[baseline] - block[model]
            n = block.group_id.nunique()
            discordant = block.loc[delta.ne(0), "group_id"].nunique()
            upper = (
                profile_upper(block, delta)
                if n >= MIN_GROUPS and discordant >= MIN_DISCORDANT
                else None
            )
            rows.append(
                {
                    "domain": domain,
                    "language": lang,
                    "bucket": bucket,
                    "endpoint": model,
                    "n": len(block),
                    "groups": n,
                    "discordant": discordant,
                    "loss": float(delta.mean()),
                    "upper": upper,
                }
            )
    return rows


def quality(frame: pd.DataFrame, value: str) -> float:
    return float(frame.groupby(["domain", "language"])[value].mean().mean())


def resource_table(frame: pd.DataFrame):
    rows = []
    for endpoint in MODELS:
        for domain, block in [("*", frame), *frame.groupby("pred_domain")]:
            rows.append(
                {
                    "endpoint": endpoint,
                    "domain": domain,
                    "cost": float(block[f"gpu_{endpoint}"].mean()),
                    "p95": float(block[f"lat_{endpoint}"].quantile(0.95)),
                }
            )
    return rows


def route(frame: pd.DataFrame, policy: dict, strategy: str, variant: dict | None = None):
    baseline = policy["B0"]
    mode = variant["mode"] if variant else "standard"
    resources = {(row["endpoint"], row["domain"]): row for row in policy["resources"]}
    profiles = {
        (row["endpoint"], row["domain"], row["language"], row["bucket"]): row["upper"]
        for row in policy["profiles"].get(mode, [])
        if row["upper"] is not None
    }
    result = []
    for row in views(frame, mode).itertuples():
        costs = {
            model: resources.get((model, row.pred_domain), resources[model, "*"])
            for model in MODELS
        }
        feasible = sorted(
            (model for model in MODELS if costs[model]["p95"] < DEADLINE),
            key=lambda model: (costs[model]["cost"], costs[model]["p95"], model),
        )
        chosen = baseline if baseline in feasible else None
        reason = "fixed"
        if strategy == "B1":
            chosen = next(iter(feasible), None)
            reason = "cheapest"
        elif strategy == "MVP" and variant:
            domain, lang, bucket = row.routed_domain, row.routed_lang, row.bucket
            if "unknown" in (domain, lang):
                reason = "unknown"
            else:
                eligible = []
                for model in feasible:
                    bound = profiles.get((model, domain, lang, bucket))
                    if bound is None and bucket == "simple":
                        bound = profiles.get((model, domain, lang, "all"))
                    if model != baseline and bound is not None and bound <= variant["margin"]:
                        eligible.append(model)
                available = [model for model in feasible if model == baseline or model in eligible]
                chosen = next(iter(available), None)
                reason = "profile" if chosen and chosen != baseline else "quality_gate"
        result.append((chosen, reason if chosen else "no_feasible_model"))
    return result


def replay(frame: pd.DataFrame, policy: dict, strategy: str, variant: dict | None = None):
    choices = route(frame, policy, strategy, variant)
    output = frame[["task_id", "source", "domain", "language", "group_id"]].copy()
    output[["endpoint", "reason"]] = pd.DataFrame(choices, index=frame.index)
    output["quality"] = 0
    output["cost"] = 0.0
    output["latency"] = float(DEADLINE)
    output["outcome"] = "no_feasible_model"
    output["forecast"] = 0.0
    resources = {(row["endpoint"], row["domain"]): row["cost"] for row in policy["resources"]}
    for model in MODELS:
        mask = output.endpoint.eq(model)
        if not mask.any():
            continue
        output.loc[mask, "quality"] = frame.loc[mask, model]
        output.loc[mask, "cost"] = frame.loc[mask, f"gpu_{model}"]
        output.loc[mask, "latency"] = frame.loc[mask, f"lat_{model}"]
        output.loc[mask, "outcome"] = frame.loc[mask, f"grade_{model}"]
        output.loc[mask, "forecast"] = frame.loc[mask, "pred_domain"].map(
            lambda domain, model=model: resources.get((model, domain), resources[model, "*"])
        )
    return output


def fit(profile: pd.DataFrame, validation: pd.DataFrame):
    if (
        set(profile.group_id) & set(validation.group_id)
        or set(profile.split) != {"profile"}
        or set(validation.split) != {"validation"}
    ):
        raise ValueError("Для обучения и настройки нужны непересекающиеся части")
    rank = sorted(
        MODELS,
        key=lambda model: (-quality(validation, model), validation[f"gpu_{model}"].mean(), model),
    )
    policy = {
        "B0": rank[0],
        "reserve": rank[1],
        "resources": resource_table(profile),
        "profiles": {
            mode: profile_table(profile, rank[0], mode)
            for mode in ("standard", "complex", "declared", "no_language")
        },
    }
    fixed = replay(validation, policy, "B0")
    checks = []
    for mode in policy["profiles"]:
        for margin in MARGINS:
            variant = {"mode": mode, "margin": margin}
            candidate = replay(validation, policy, "MVP", variant)
            diff = fixed.assign(loss=fixed.quality - candidate.quality)
            limit = float(diff.groupby(["domain", "language"]).loss.mean().max())
            loss = quality(diff, "loss")
            checks.append(
                dict(
                    **variant,
                    loss=loss,
                    worst_loss=limit,
                    quality=quality(candidate, "quality"),
                    forecast=float(candidate.forecast.mean()),
                    mean_cost=float(candidate.cost.mean()),
                    changed=int(fixed.endpoint.ne(candidate.endpoint).sum()),
                    feasible=loss <= 0.02 + 1e-12 and limit <= 0.05 + 1e-12,
                )
            )
    eligible = [
        row
        for row in checks
        if row["mode"] in ("standard", "complex")
        and row["feasible"]
        and row["changed"]
        and row["forecast"] < fixed.forecast.mean()
    ]
    chosen = min(
        eligible,
        key=lambda row: (row["forecast"], row["loss"], row["mode"] != "standard", row["margin"]),
        default=None,
    )
    policy["selected"] = {"mode": chosen["mode"], "margin": chosen["margin"]} if chosen else None
    policy["validation"] = checks
    return policy
