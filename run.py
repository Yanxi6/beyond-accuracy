"""Run the comparisons and export aggregate results only."""
import json
from pathlib import Path
from dataset import prepare, source_tables
from plots import comparison_chart, error_chart
from experiment import run


def export(report, folder):
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    for name in ("results", "folds", "intervals", "validation"):
        report[name].to_csv(folder / f"{name}.csv", index=(name == "results"), float_format="%.8f")
    (folder / "matrices.json").write_text(json.dumps(report["matrices"], indent=2) + "\n")


if __name__ == "__main__":
    X, y, ambiguous = prepare(source_tables())
    experiments = [
        ("all_groups", X, None),
        ("without_ambiguous", X, ambiguous),
        ("without_grades", X.drop(columns=["G1", "G2", "G3"]), None),
    ]
    for name, features, mask in experiments:
        print(f"Running {name}", flush=True)
        report = run(features, y, exclude=mask)
        export(report, Path("results") / name)
        print(report["results"].round(3).to_string(), flush=True)
        print(report["folds"].to_string(index=False), flush=True)
        print(report["intervals"].round(3).to_string(index=False), flush=True)
        if name == "all_groups":
            comparison_chart(report["results"]).savefig("results/accuracy-recall.png")
            error_chart(report).savefig("results/decisions.png")
