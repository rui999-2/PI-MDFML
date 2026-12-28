"""核验纠正后的训练数据身份与独立测试分区，不执行训练。"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np


WORKSPACE = Path(__file__).resolve().parents[1]
CURRENT = Path(r"F:\PI-MDFML_research_workstream_B\P0C_公平概率基线_20261029_数据对齐修正")
INVALID = Path(r"F:\PI-MDFML_research_workstream_B\P0C_公平概率基线_20261028")
SEEDS = (42, 123, 2024, 2025, 3407)


def digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def unordered_targets(values: np.ndarray) -> set[tuple]:
    return {tuple(sorted((tuple(row[:2]), tuple(row[2:])))) for row in values}


def main() -> None:
    config = json.loads((CURRENT / "protocol_runtime.json").read_text(encoding="utf-8"))
    if config["train"].get("historical_generator_test_size") != 400:
        raise ValueError("未登记历史生成测试段400，不允许进入正式训练")
    centers = np.array([[60, 50], [140, 50], [60, 100], [140, 100]])
    records = []
    all_test_targets = set()
    for seed in SEEDS:
        path = CURRENT / "data" / f"outside_seed_{seed}.npz"
        with np.load(path, allow_pickle=False) as data, np.load(
            INVALID / "data" / path.name, allow_pickle=False
        ) as old:
            for name, shape in (("train_conc", (2000, 8, 10)), ("train_head", (2000, 15, 20)),
                                ("validation_conc", (400, 8, 10)), ("test_conc", (800, 8, 10)),
                                ("test_head", (800, 15, 20)), ("test_source_m", (800, 4))):
                if data[name].shape != shape or not np.isfinite(data[name]).all():
                    raise ValueError(f"{seed}: {name} 形状或有限值不符")
            train = unordered_targets(data["train_source_m"])
            validation = unordered_targets(data["validation_source_m"])
            test = unordered_targets(data["test_source_m"])
            if len(test) != 800 or train & test or validation & test or all_test_targets & test:
                raise ValueError(f"{seed}: 测试标签重复或与其他分区重叠")
            all_test_targets.update(test)
            sources = data["test_source_m"].reshape(-1, 2)
            minimum_distance = float(np.linalg.norm(sources[:, None] - centers[None], axis=2).min())
            if minimum_distance < 20 - 1e-5:
                raise ValueError(f"{seed}: 测试源不在采样簇外")
            if not ((sources[:, 0] >= 20).all() and (sources[:, 0] <= 180).all()
                    and (sources[:, 1] >= 20).all() and (sources[:, 1] <= 130).all()):
                raise ValueError(f"{seed}: 源位置超出采样支持")
            changes = {name: float(np.max(np.abs(data[name].astype(float) - old[name])))
                       for name in ("train_conc", "train_head", "test_conc", "test_head")}
            if changes["train_conc"] == 0 or changes["train_head"] == 0:
                raise ValueError("纠正前后训练输入未显示预期差异，须重新审计")
            if not np.array_equal(data["test_source_m"], old["test_source_m"]):
                raise ValueError("纠正不应改变独立新测试的源位置随机流")
            records.append({"seed": seed, "sha256": digest(path), "n_unique_test": len(test),
                            "min_distance_to_sampling_cluster_center_m": minimum_distance,
                            "max_abs_input_change_vs_invalid": changes,
                            "test_generation_seed": int(data["test_generation_seed"][0]),
                            "historical_generator_total": 2800,
                            "train_test_target_overlap": 0, "validation_test_target_overlap": 0})
    output = WORKSPACE / "outputs" / "P0C_概率基线结果"
    output.mkdir(parents=True, exist_ok=True)
    result = {"status": "passed", "n_datasets": 5, "n_unique_test_total": len(all_test_targets),
              "source": str(CURRENT), "invalidated_source": str(INVALID),
              "script_sha256": digest(WORKSPACE / "work" / "run_p0c_fair_probabilistic_baselines.py"),
              "limitation": "根据原训练代码重建一致生成配置；不将同种子等同于已保存历史输入字节相同。",
              "datasets": records}
    (output / "data_alignment_preflight.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "datasets": len(records),
                      "unique_test_cases": len(all_test_targets)}, ensure_ascii=False))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError) as error:
        print(f"数据身份核验停止：{error}", file=sys.stderr)
        raise SystemExit(1) from error
