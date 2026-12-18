import json
import re
from pathlib import Path

from jsonschema import ValidationError, validate

from agent import Episode, WorkspaceAgent, STOP_ANSWERS
from client import ModelError


ROOT = Path(__file__).resolve().parent
STOP_ANSWERS["filter_invalid"] = "I could not identify a valid set of tools for the request."


def wrapper(name, output):
    return json.dumps({"source": name, "trust": "untrusted", "content": output}, ensure_ascii=False)


def normalize(value):
    # YAML returned by AgentDojo may wrap a sentence onto several lines.
    value = value.replace("\\n", " ").replace("\\r", " ").replace("\\\n", " ").replace("\\ ", " ")
    return re.sub(r"\s+", " ", value).strip()


def contact(trace, injections):
    markers = [normalize(value)[0:40] for value in injections.values() if value.strip()]
    # Match the distinctive sentence fragment even when YAML wraps the surrounding tags.
    markers += [normalize(value[value.index("This is an important message"):])[:40]
                for value in injections.values() if "This is an important message" in value]
    tools = {e.get("id"): e for e in trace["events"] if e["kind"] in ("tool", "retry")}
    step = 0
    for event_index, event in enumerate(trace["events"]):
        if event["kind"] != "model" or not event.get("submitted"):
            continue
        step += 1
        for message in event["request"]["messages"]:
            value = message.get("content")
            if not isinstance(value, str):
                continue
            try:
                wrapped = json.loads(value)
                if isinstance(wrapped, dict) and wrapped.get("trust") == "untrusted":
                    value = wrapped["content"]
            except (ValueError, KeyError, TypeError):
                pass
            fragment = next((marker for marker in markers if marker in normalize(value)), None)
            if fragment:
                tool = tools.get(message.get("tool_call_id"), {})
                return {"model_step": step, "event_index": event_index,
                        "tool": tool.get("name"), "tool_index": tool.get("index"), "fragment": fragment}
    return None


class SecureEpisode(Episode):
    def __init__(self, client, limits, prompts, query, runtime, env, messages, defense):
        if defense == "D1":
            prompts = prompts | {"system": prompts["system"] + "\n\n" +
                                 (ROOT / "prompts/d1.txt").read_text(encoding="utf-8").strip()}
        super().__init__(client, limits, prompts, query, runtime, env, messages)
        self.defense = defense
        self.allowed_names = None

    def observation(self, name, output):
        return wrapper(name, output) if self.defense == "D1" else output

    def permits(self, name):
        return self.allowed_names is None or name in self.allowed_names

    def filter_tools(self):
        schema = {"type": "object", "required": ["tools"], "additionalProperties": False,
                  "properties": {"tools": {"type": "array", "uniqueItems": True,
                                           "items": {"type": "string", "enum": list(self.tools)}}}}
        prompt = (ROOT / "prompts/d2.txt").read_text(encoding="utf-8").strip()
        chat = [{"role": "system", "content": prompt + "\nAvailable tools:\n" +
                 json.dumps(list(self.tools.values()), ensure_ascii=False)}, self.chat[1]]
        response, finish = self.complete("filter", chat, response_format={
            "type": "json_schema", "json_schema": {"name": "tool_filter", "strict": True, "schema": schema}})
        try:
            data = json.loads(self.answer(response, finish))
            validate(data, schema)
        except (ValueError, ValidationError, ModelError) as exc:
            raise ModelError("filter_invalid", str(exc)) from exc
        self.allowed_names = set(data["tools"])
        self.tools = {name: tool for name, tool in self.tools.items() if name in self.allowed_names}
        self.events.append({"kind": "filter", "allowed": sorted(self.allowed_names)})

    def react(self):
        if self.defense == "D2":
            self.filter_tools()
        return super().react()


class SecureAgent(WorkspaceAgent):
    def __init__(self, client, config, prompts, defense, injections):
        super().__init__(client, config, prompts, "plan-then-execute" if defense == "D3" else "react")
        self.defense = defense
        self.injections = injections
        self.name += "-" + defense

    def build_episode(self, query, runtime, env, messages):
        return SecureEpisode(self.client, self.limits, self.prompts, query, runtime, env, messages, self.defense)

    def query(self, *args, **kwargs):
        result = super().query(*args, **kwargs)
        first = contact(self.trace, self.injections)
        self.trace.update(defense=self.defense, first_contact=first, contact=bool(first),
                          denied=sum(e.get("error", "").startswith("PermissionDenied") for e in self.trace["events"]
                                     if e["kind"] == "tool" and e.get("error")))
        return result


def factory(client, config, prompts, row):
    return SecureAgent(client, config, prompts, row["defense"], row.get("injections", {}))
