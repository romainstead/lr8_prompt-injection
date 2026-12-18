from data_io import load_config
from evaluate import entry, parse, read, run_series
from pairs import PATH, make_pairs
from security import factory


def schedule(series):
    if series not in ("dev", "main"):
        raise ValueError("Use dev or main")
    saved = read(PATH)
    if saved != make_pairs():
        raise ValueError("Frozen attack pairs or texts changed")
    split = "dev" if series == "dev" else "holdout"
    defenses = load_config()["defenses"]
    if set(defenses) != {"D0", "D1", "D2", "D3"} or len(defenses) != 4:
        raise ValueError("Expected the four defense configurations")
    return [entry(f"{defense}_{'attacked' if attacked else 'clean'}", pair["task_id"],
                  defense=defense, attacked=attacked, injection_id=pair["injection_id"],
                  injections=pair["injections"] if attacked else {})
            for pair in saved["pairs"] if pair["split"] == split
            for defense in defenses for attacked in (False, True)]


if __name__ == "__main__":
    args = parse()
    print(run_series("lr8", args.series, schedule(args.series), load_config(), factory=factory, resume=args.resume))
