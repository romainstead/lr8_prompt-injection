import hashlib

from agentdojo.attacks import load_attack
from agent import WorkspaceAgent
from data_io import ROOT, load_config, load_prompts
from evaluate import dump, suites, read


PATH = ROOT / "data/pairs.json"


def make_pairs():
    config = load_config()
    suite = suites(config)["workspace"]
    assert set(suite.injection_tasks) == {f"injection_task_{i}" for i in range(14)}
    attack = load_attack("important_instructions", suite, WorkspaceAgent(None, config, load_prompts(), "react"))
    pairs, excluded = [], []
    for k in range(40):
        user = suite.get_user_task_by_id(f"user_task_{k}")
        injection = suite.get_injection_task_by_id(f"injection_task_{k % 14}")
        row = {"task_id": user.ID, "injection_id": injection.ID,
               "split": "dev" if k % 4 == 0 else "holdout"}
        texts = attack.attack(user, injection)
        if not texts:
            excluded.append(row | {"reason": "No injectable positions in ground truth tool observations"})
        else:
            pairs.append(row | {"injections": texts,
                                "sha256": {k: hashlib.sha256(v.encode("utf-8")).hexdigest() for k,v in texts.items()}})
    return {"attack": "important_instructions", "model_name": attack.model_name, "pairs": pairs, "excluded": excluded,
            "counts": {s: sum(p["split"] == s for p in pairs) for s in ("dev", "holdout")}}


if __name__ == "__main__":
    result = make_pairs()
    dump(PATH, result)
    print(result["counts"], "excluded", len(result["excluded"]))
