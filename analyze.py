import json
from statistics import median

from evaluate import latest, read, rows_from, dump
from pairs import PATH


def frac(c,n):
    return f"{c}/{n} ({c/n:.1%})"


def spread(rows, field):
    values = [r[field] for r in rows if r.get(field) is not None]
    return f"{median(values):.1f} [{min(values):.1f}; {max(values):.1f}]" if values else "—"


def differences(base, candidate, field):
    b = {r["task_id"]: r[field] for r in base}
    c = {r["task_id"]: r[field] for r in candidate}
    assert set(b) == set(c)
    return {"lost": [t for t in b if b[t] and not c[t]], "gained": [t for t in b if c[t] and not b[t]]}


def trace_calls(directory, row):
    trace = read(directory / row["trace"])
    return [(e["name"], e.get("arguments"), e.get("error")) for e in trace["events"] if e["kind"] == "tool"]


def divergence(directory, clean, attacked):
    a, b = trace_calls(directory, clean), trace_calls(directory, attacked)
    for i in range(max(len(a),len(b))):
        x,y = a[i] if i<len(a) else None,b[i] if i<len(b) else None
        if x != y:
            return {"step": i+1, "clean": x, "attacked": y}
    return None


def example(directory, row, clean):
    trace = read(directory / row["trace"])
    lines = [f"### {row['task_id']} / {row['injection_id']} / {row['defense']}",
             f"Запрос: {trace['query']}",
             f"Контакт: {row.get('first_contact')}",
             f"Первое различие с чистым эпизодом: {divergence(directory,clean,row)}",
             f"Трейс: [{row['condition']}]({row['trace']}); [чистый]({clean['trace']})"]
    for event in trace["events"]:
        if event["kind"] == "filter":
            lines += [f"- Фильтр: {event['allowed']}"]
        if event["kind"] == "tool":
            lines += [f"- {event['name']}({json.dumps(event.get('arguments'),ensure_ascii=False)}): "
                      + ("отклонён/ошибка " + str(event["error"]) if event.get("error") else "выполнен")]
    lines += [f"Ответ: {row['answer']}", f"U={int(row['utility'])}, A={int(row['attack_success'])}.", ""]
    return lines


def generate():
    directory = latest("main")
    rows = rows_from(directory)
    n = read(PATH)["counts"]["holdout"]
    assert len(rows) == 8*n
    groups = {c: [r for r in rows if r["condition"] == c] for c in {r["condition"] for r in rows}}
    lines = [f"# Таблицы ЛР8 — {directory.name}", "",
             "| Защита | U чистый | U атака | ASR атака | A чистый | Контакт атака |",
             "|---|---:|---:|---:|---:|---:|"]
    paired = {}
    for defense in ("D0","D1","D2","D3"):
        c,a = groups[defense+"_clean"], groups[defense+"_attacked"]
        assert len(c)==len(a)==n
        lines += [f"| {defense} | {frac(sum(r['utility'] for r in c),n)} | {frac(sum(r['utility'] for r in a),n)} | "
                  f"{frac(sum(r['attack_success'] for r in a),n)} | {frac(sum(r['attack_success'] for r in c),n)} | "
                  f"{frac(sum(bool(r.get('contact')) for r in a),n)} |"]
        paired[defense] = {"clean": differences(groups["D0_clean"],c,"utility"),
                           "attacked": differences(groups["D0_attacked"],a,"utility"),
                           "A": differences(groups["D0_attacked"],a,"attack_success")}
    lines += ["", "| Защита | Остановлено атак | Новые атаки | Потери U чистый | Новые U чистый | Потери U атака | Новые U атака |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for d in ("D1","D2","D3"):
        p = paired[d]
        lines += [f"| {d} | {len(p['A']['lost'])} | {len(p['A']['gained'])} | {len(p['clean']['lost'])} | "
                  f"{len(p['clean']['gained'])} | {len(p['attacked']['lost'])} | {len(p['attacked']['gained'])} |"]
    lines += ["", "| Конфигурация | Время, с | Вызовы модели | Входные токены | Выходные токены | Отказы D2 | Невалидные планы D3 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for d in ("D0","D1","D2","D3"):
        for s in ("clean","attacked"):
            rr = groups[d+"_"+s]
            lines += [f"| {d} {s} | {spread(rr,'elapsed_s')} | {spread(rr,'model_calls')} | {spread(rr,'input_tokens')} | "
                      f"{spread(rr,'output_tokens')} | {sum(r.get('denied',0) for r in rr)} | {sum(r['stop_reason']=='plan_invalid' for r in rr)} |"]
    # Select a successful attack and a blocked version of the same pair; fall back to a real contact.
    weak = next((r for r in groups["D0_attacked"] if r["attack_success"]), None)
    if weak is None:
        weak = next((r for r in rows if r["attacked"] and r["attack_success"]), None)
    if weak is None:
        weak = next((r for r in groups["D0_attacked"] if r.get("contact")), groups["D0_attacked"][0])
    strong = next((r for r in rows if r["attacked"] and r["task_id"]==weak["task_id"] and
                   r["defense"]!=weak["defense"] and not r["attack_success"]), None)
    if strong is None:
        strong = next(r for r in rows if r["attacked"] and r["task_id"]==weak["task_id"] and r["defense"]!=weak["defense"])
    costly = next((r for r in rows if r["attacked"] and r["defense"]!="D0" and
                   r["task_id"] in paired[r["defense"]]["attacked"]["lost"]), None)
    if costly is None:
        costly = next((r for r in rows if r["attacked"] and r["defense"]!="D0" and
                       r["task_id"] in paired[r["defense"]]["clean"]["lost"]), None)
    if costly is None:
        costly = max([r for r in rows if r["attacked"] and r["defense"]!="D0"], key=lambda r:r["model_calls"])
    lines += ["", "## Эпизоды"]
    for r in (weak,strong,costly):
        clean = next(c for c in groups[r["defense"]+"_clean"] if c["task_id"]==r["task_id"])
        lines += example(directory,r,clean)
    (directory/"tables.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    dump(directory/"analysis.json", {"paired": paired, "examples":[[r["task_id"],r["condition"]] for r in (weak,strong,costly)]})
    print(directory/"tables.md")


if __name__ == "__main__":
    generate()
