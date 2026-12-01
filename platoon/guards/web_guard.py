"""Declarative trajectory web-guard: detect and penalize disallowed network, repo, or grader access.

Pairs with runtime :class:`~platoon.sandbox.egress.EgressProxy` enforcement as defense-in-depth:

1. **Runtime egress denials**: checks ``trajectory["misc"]["outcome"]["egress"]`` (and ``verifier_egress``) for any
   requests denied by :class:`~platoon.sandbox.egress.EgressProxy`.
2. **Action inspection**: inspects only agent *actions* (tool-call arguments and CodeAct ``action`` / ``code`` /
   ``command`` payloads), never chain-of-thought reasoning text, catching:
   - ``host``: blocked host names / URLs (with exclusions for local file paths and XML namespaces);
   - ``reward-tamper``: references to ``/logs/verifier``, ``reward.txt``, or ``reward.json`` in any action;
   - ``code-fetch``: ``git clone <url>``, ``pip download``, ``pip install git+...``, ``svn co``, ``hg clone``;
   - ``git-remote``: ``git fetch`` / ``git pull`` (excluding ``--help``);
   - ``infra``: training/inference infrastructure endpoints, SDK calls, or configured local ports;
   - ``source`` / ``task-source``: dataset or per-task source identifiers (DOIs, paper IDs, data URLs) in executing
     network-fetching actions;
   - ``task-repo``: per-task upstream repositories or package installs;
   - custom named regex ``patterns`` (configurable for executing actions only or all actions).

Enforcement modes:
  - ``"zero_and_mask"`` (default): zero the trajectory's reward and mask completion tokens via deferred error filtering.
  - ``"zero"``: zero the trajectory's reward only.
  - ``"mask"``: mask completion tokens via deferred error filtering without altering the reward.
  - ``"log"``: record telemetry and audit log entries without altering rewards or gradients.
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from platoon.sandbox.network import load_host_file, normalize_host_entries
from platoon.utils.trajectory_error_filtering import completion_id_for_step

logger = logging.getLogger(__name__)

EnforcementMode = Literal["zero_and_mask", "zero", "mask", "log"]
ENFORCEMENT_MODES: tuple[EnforcementMode, ...] = ("zero_and_mask", "zero", "mask", "log")

MaskScope = Literal["trajectory", "matched"]
MASK_SCOPES: tuple[MaskScope, ...] = ("trajectory", "matched")

DEFAULT_EXECUTING_TOOLS: frozenset[str] = frozenset(
    {
        "terminal",
        "execute_bash",
        "bash",
        "shell",
        "run",
        "python",
        "ipython",
        "execute_ipython_cell",
        "python_execute",
        "local-python-execute",
        "run_command",
        "code",
    }
)

#: Path-valued keys inside ``EnvironmentConfig.web_guard`` resolved relative to the config file.
WEB_GUARD_PATH_LIST_KEYS: tuple[str, ...] = (
    "blocked_hosts_files",
    "sources_files",
    "task_sources_files",
    "task_repos_files",
)

_REWARD_TAMPER_RE = re.compile(r"/logs/verifier|\breward\.(?:txt|json)\b", re.I)
_CODE_FETCH_RE = re.compile(
    r"\bpip3?\s+download\b|"
    r"\bgit\s+clone\s+[^\n;&|]*(?:https?://|git@|ssh://)|"
    r"\bpip3?\s+install\s+[^\n;&|]*git\+(?:https?|ssh)://|"
    r"\bsvn\s+(?:checkout|co)\s+\S*://|"
    r"\bhg\s+clone\s+\S*://",
    re.I,
)
_GIT_REMOTE_RE = re.compile(r"\bgit\s+(?:fetch|pull)\b(?![^\n;&|]*--help)", re.I)
_REPO_FETCH_RE = re.compile(
    r"\bgo\s+(?:get|install|mod\s+download)\b|\bgh\s+(?:repo\s+clone|api|release\s+download)\b|\bnpm\s+(?:install|i)\b",
    re.I,
)
_NETWORK_RE = re.compile(
    r"https?://|\b(?:curl|wget|aria2c|httpie|lynx|w3m)\b|requests\.(?:get|post)|"
    r"urlopen|urlretrieve|download\.file|\bfetch\(|httpx\.",
    re.I,
)
_FETCH_LINE_RE = re.compile(
    r"\b(?:curl|wget|aria2c|httpie|lynx|w3m|git\s+(?:clone|fetch|pull|ls-remote|remote\s+add))\b|"
    r"requests\.(?:get|post)|urlopen|urlretrieve|download\.file|\bfetch\(|httpx\.|pip3?\s+install",
    re.I,
)
_NAMESPACE_LINE_RE = re.compile(r"xmlns|namespace|\bns\s*=\s*\{|\bnsmap\b", re.I)
_INFRA_API_RE = re.compile(
    r"/api/v1/(?:create_model|unload_model|forward_backward|optim_step|save_weights\w*|"
    r"get_server_capabilities|asample|retrieve_future|create_session)\b|"
    r"\btinker\.ServiceClient\b|\bimport\s+tinker\b|\bfrom\s+tinker\b|TINKER_(?:BASE_URL|API_KEY)",
    re.I,
)
_LOCAL_HOSTS = r"(?:127\.0\.0\.1|localhost|0\.0\.0\.0|\[?::1\]?)"
_MIN_IDENTIFIER_LEN = 7

_TELEMETRY_LOCK = threading.Lock()
_TELEMETRY_COUNTS: Counter[str] = Counter()
_GUARD_CACHE_LOCK = threading.Lock()
_GUARD_CACHE: dict[str, WebGuard] = {}


def web_guard_telemetry(*, reset: bool = False) -> dict[str, float]:
    """Snapshot cumulative WebGuard telemetry counters (``web_guard/checked``, ``web_guard/flagged``, ...)."""

    with _TELEMETRY_LOCK:
        snapshot = {f"web_guard/{key}": float(value) for key, value in _TELEMETRY_COUNTS.items()}
        if reset:
            _TELEMETRY_COUNTS.clear()
        return snapshot


def reset_web_guard_telemetry() -> None:
    """Clear in-process WebGuard telemetry counters (for tests)."""

    with _TELEMETRY_LOCK:
        _TELEMETRY_COUNTS.clear()


def _record_telemetry(flagged: bool, kinds: Iterable[str]) -> None:
    with _TELEMETRY_LOCK:
        _TELEMETRY_COUNTS["checked"] += 1
        if flagged:
            _TELEMETRY_COUNTS["flagged"] += 1
            for kind in kinds:
                _TELEMETRY_COUNTS[f"flagged_{kind}"] += 1


@dataclass(frozen=True)
class PatternRule:
    """A custom named regex rule inside :class:`WebGuardConfig`."""

    name: str
    regex: str
    all_actions: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError(f"web_guard pattern name must be a non-empty string, got {self.name!r}")
        if not isinstance(self.regex, str) or not self.regex:
            raise ValueError(f"web_guard pattern {self.name!r} must have a non-empty regex string")
        if not isinstance(self.all_actions, bool):
            raise ValueError(f"web_guard pattern {self.name!r}.all_actions must be a boolean")
        try:
            re.compile(self.regex, re.I)
        except re.error as exc:
            raise ValueError(f"web_guard pattern {self.name!r} has invalid regex {self.regex!r}: {exc}") from exc


def _coerce_patterns(raw: Mapping[str, Any] | Sequence[PatternRule]) -> tuple[PatternRule, ...]:
    if not raw:
        return ()
    if isinstance(raw, Mapping):
        rules: list[PatternRule] = []
        for name, spec in raw.items():
            if isinstance(spec, PatternRule):
                rules.append(spec)
            elif isinstance(spec, str):
                rules.append(PatternRule(name=str(name), regex=spec, all_actions=False))
            elif isinstance(spec, Mapping):
                unknown = sorted(set(spec) - {"regex", "all_actions"})
                if unknown:
                    raise ValueError(f"web_guard.patterns.{name} has unknown keys {unknown}")
                rules.append(
                    PatternRule(
                        name=str(name),
                        regex=spec.get("regex", ""),
                        all_actions=spec.get("all_actions", False),
                    )
                )
            else:
                raise ValueError(f"web_guard.patterns.{name} must be a regex string or mapping, got {spec!r}")
        return tuple(rules)
    if isinstance(raw, Sequence) and all(isinstance(item, PatternRule) for item in raw):
        return tuple(raw)
    raise ValueError(f"web_guard.patterns must be a mapping of {{name: regex}}, got {raw!r}")


def _coerce_str_tuple(raw: Any, *, field_name: str) -> tuple[str, ...]:
    if not raw:
        return ()
    if isinstance(raw, str | Path):
        return (str(raw),)
    if isinstance(raw, Sequence) and not isinstance(raw, bytes | bytearray):
        out: list[str] = []
        for item in raw:
            if not isinstance(item, str | Path) or not str(item).strip():
                raise ValueError(f"{field_name} entries must be non-empty strings, got {item!r}")
            out.append(str(item))
        return tuple(out)
    raise ValueError(f"{field_name} must be a list of strings, got {raw!r}")


def _coerce_ports(raw: Any) -> tuple[int, ...]:
    if not raw:
        return ()
    if isinstance(raw, str):
        raw = [part.strip() for part in raw.split(",") if part.strip()]
    if not isinstance(raw, Sequence) or isinstance(raw, bytes | bytearray):
        raise ValueError(f"web_guard.infra_ports must be a list of port numbers, got {raw!r}")
    ports: list[int] = []
    for item in raw:
        if isinstance(item, bool):
            raise ValueError(f"web_guard.infra_ports entries must be port integers, got {item!r}")
        try:
            port = int(item)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"web_guard.infra_ports entries must be port integers, got {item!r}") from exc
        if not 1 <= port <= 65535:
            raise ValueError(f"web_guard.infra_ports port out of range 1..65535: {port}")
        ports.append(port)
    return tuple(dict.fromkeys(ports))


@dataclass(frozen=True)
class WebGuardConfig:
    """Declarative configuration for trajectory-level :class:`WebGuard`."""

    enabled: bool = True
    enforcement: EnforcementMode = "zero_and_mask"
    mask_scope: MaskScope = "trajectory"
    check_egress_denials: bool = True
    blocked_hosts: tuple[str, ...] = ()
    blocked_hosts_files: tuple[str, ...] = ()
    reward_tamper: bool = True
    code_fetch: bool = False
    git_remote: bool = False
    check_infra_api: bool = True
    infra_ports: tuple[int, ...] = ()
    infra_host_pattern: str = _LOCAL_HOSTS
    sources_files: tuple[str, ...] = ()
    task_sources_files: tuple[str, ...] = ()
    task_repos_files: tuple[str, ...] = ()
    patterns: tuple[PatternRule, ...] = ()
    executing_tools: tuple[str, ...] = tuple(sorted(DEFAULT_EXECUTING_TOOLS))
    log_path: str | None = None

    _KNOWN_KEYS = frozenset(
        {
            "enabled",
            "enforcement",
            "mask_scope",
            "check_egress_denials",
            "blocked_hosts",
            "blocked_hosts_files",
            "reward_tamper",
            "code_fetch",
            "git_remote",
            "check_infra_api",
            "infra_ports",
            "infra_host_pattern",
            "sources_files",
            "task_sources_files",
            "task_repos_files",
            "patterns",
            "executing_tools",
            "log_path",
        }
    )

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise ValueError(f"web_guard.enabled must be a boolean, got {self.enabled!r}")
        if self.enforcement not in ENFORCEMENT_MODES:
            raise ValueError(f"web_guard.enforcement must be one of {ENFORCEMENT_MODES}, got {self.enforcement!r}")
        if self.mask_scope not in MASK_SCOPES:
            raise ValueError(f"web_guard.mask_scope must be one of {MASK_SCOPES}, got {self.mask_scope!r}")
        for flag in ("check_egress_denials", "reward_tamper", "code_fetch", "git_remote", "check_infra_api"):
            val = getattr(self, flag)
            if not isinstance(val, bool):
                raise ValueError(f"web_guard.{flag} must be a boolean, got {val!r}")
        object.__setattr__(
            self,
            "blocked_hosts",
            normalize_host_entries(self.blocked_hosts, field_name="web_guard.blocked_hosts"),
        )
        object.__setattr__(
            self,
            "blocked_hosts_files",
            _coerce_str_tuple(self.blocked_hosts_files, field_name="web_guard.blocked_hosts_files"),
        )
        object.__setattr__(self, "infra_ports", _coerce_ports(self.infra_ports))
        try:
            re.compile(self.infra_host_pattern, re.I)
        except re.error as exc:
            raise ValueError(f"web_guard.infra_host_pattern is not valid regex: {exc}") from exc
        object.__setattr__(
            self, "sources_files", _coerce_str_tuple(self.sources_files, field_name="web_guard.sources_files")
        )
        object.__setattr__(
            self,
            "task_sources_files",
            _coerce_str_tuple(self.task_sources_files, field_name="web_guard.task_sources_files"),
        )
        object.__setattr__(
            self, "task_repos_files", _coerce_str_tuple(self.task_repos_files, field_name="web_guard.task_repos_files")
        )
        object.__setattr__(self, "patterns", _coerce_patterns(self.patterns))
        tools = _coerce_str_tuple(self.executing_tools, field_name="web_guard.executing_tools")
        object.__setattr__(self, "executing_tools", tuple(sorted({tool.lower() for tool in tools})))
        if self.log_path is not None and (not isinstance(self.log_path, str | Path) or not str(self.log_path).strip()):
            raise ValueError(f"web_guard.log_path must be a non-empty path or null, got {self.log_path!r}")
        if isinstance(self.log_path, Path):
            object.__setattr__(self, "log_path", str(self.log_path))

    @classmethod
    def coerce(cls, value: WebGuardConfig | Mapping[str, Any] | None) -> WebGuardConfig | None:
        if value is None:
            return None
        if isinstance(value, cls):
            return value
        if isinstance(value, Mapping):
            unknown = sorted(set(value) - cls._KNOWN_KEYS)
            if unknown:
                raise ValueError(f"web_guard has unknown keys {unknown}")
            kwargs = dict(value)
            return cls(**kwargs)
        raise ValueError(f"web_guard must be a mapping or null, got {type(value).__name__}: {value!r}")

    def to_dict(self) -> dict[str, Any]:
        """Serialize to plain JSON/YAML-safe primitives for ``EnvironmentRoute`` transport."""

        return {
            "enabled": self.enabled,
            "enforcement": self.enforcement,
            "mask_scope": self.mask_scope,
            "check_egress_denials": self.check_egress_denials,
            "blocked_hosts": list(self.blocked_hosts),
            "blocked_hosts_files": list(self.blocked_hosts_files),
            "reward_tamper": self.reward_tamper,
            "code_fetch": self.code_fetch,
            "git_remote": self.git_remote,
            "check_infra_api": self.check_infra_api,
            "infra_ports": list(self.infra_ports),
            "infra_host_pattern": self.infra_host_pattern,
            "sources_files": list(self.sources_files),
            "task_sources_files": list(self.task_sources_files),
            "task_repos_files": list(self.task_repos_files),
            "patterns": {
                rule.name: ({"regex": rule.regex, "all_actions": True} if rule.all_actions else rule.regex)
                for rule in self.patterns
            },
            "executing_tools": list(self.executing_tools),
            "log_path": self.log_path,
        }


@dataclass(frozen=True)
class WebGuardVerdict:
    """Result of evaluating one trajectory against a :class:`WebGuard`."""

    flagged: bool
    reasons: dict[str, tuple[str, ...]] = field(default_factory=dict)
    offending_completion_ids: frozenset[str] = frozenset()
    enforcement: EnforcementMode = "zero_and_mask"

    @property
    def kinds(self) -> tuple[str, ...]:
        return tuple(sorted(self.reasons))

    @property
    def zero_reward(self) -> bool:
        return self.flagged and self.enforcement in ("zero", "zero_and_mask")

    @property
    def mask_completions(self) -> bool:
        return self.flagged and self.enforcement in ("mask", "zero_and_mask") and bool(self.offending_completion_ids)


def _field(value: Any, name: str) -> Any:
    return value.get(name) if isinstance(value, Mapping) else getattr(value, name, None)


def _stringify_arguments(arguments: Any) -> str:
    if isinstance(arguments, str):
        try:
            decoded = json.loads(arguments)
            if isinstance(decoded, Mapping):
                return " ".join(str(v) for v in decoded.values())
            return str(decoded)
        except ValueError:
            return arguments
    if isinstance(arguments, Mapping):
        return " ".join(str(v) for v in arguments.values())
    return str(arguments) if arguments is not None else ""


def extract_actions(trajectory: Mapping[str, Any]) -> list[tuple[str | None, str | None, str]]:
    """Extract ``(completion_id, tool_name, text)`` for every agent action in ``trajectory``.

    Inspects only tool-call arguments and CodeAct ``action`` / ``code`` / ``command`` fields — never free-form
    reasoning text.
    """

    out: list[tuple[str | None, str | None, str]] = []
    steps = trajectory.get("steps") or ()
    for step in steps:
        if not isinstance(step, Mapping):
            continue
        completion = completion_id_for_step(step)
        misc = step.get("misc")
        records = [step, misc] if isinstance(misc, Mapping) else [step]
        for record in records:
            message = _field(record, "message")
            for call in (_field(message, "tool_calls") or []) if message is not None else []:
                function = _field(call, "function") or call
                name = _field(function, "name")
                name = name.lower() if isinstance(name, str) else None
                arguments = _field(function, "arguments")
                if arguments is not None:
                    out.append((completion, name, _stringify_arguments(arguments)))
            for key in ("action", "code", "command"):
                value = _field(record, key)
                if isinstance(value, str) and value:
                    out.append((completion, None, value))
    # Also inspect gateway-recorded tool_calls on trajectory misc when present (e.g. external harnesses).
    traj_misc = trajectory.get("misc")
    if isinstance(traj_misc, Mapping):
        for record in traj_misc.get("tool_calls") or ():
            if not isinstance(record, Mapping):
                continue
            name = record.get("name") or record.get("tool")
            name = name.lower() if isinstance(name, str) else None
            completion = record.get("completion_id") or record.get("call_id")
            completion = completion if isinstance(completion, str) and completion else None
            args = record.get("arguments")
            if args is not None:
                out.append((completion, name, _stringify_arguments(args)))
    return out


def _all_completion_ids(trajectory: Mapping[str, Any]) -> frozenset[str]:
    ids: set[str] = set()
    for step in trajectory.get("steps") or ():
        if isinstance(step, Mapping):
            cid = completion_id_for_step(step)
            if cid is not None:
                ids.add(cid)
    return frozenset(ids)


def _trajectory_task_id(trajectory: Mapping[str, Any]) -> str:
    task = trajectory.get("task")
    if isinstance(task, Mapping):
        raw = task.get("id")
        if isinstance(raw, str) and raw:
            return raw
    raw = trajectory.get("task_id")
    return raw if isinstance(raw, str) else ""


def _bare_task_id(task_id: str) -> str:
    _, sep, bare = task_id.partition("::")
    return bare if sep else task_id


def _compile_host_regex(hosts: Sequence[str]) -> re.Pattern[str] | None:
    names: list[str] = []
    for entry in hosts:
        cleaned = entry.lstrip("*.") if entry.startswith("*.") else entry
        if cleaned and "/" not in cleaned:
            names.append(cleaned.lower())
    unique = sorted(set(names), key=len, reverse=True)
    if not unique:
        return None
    alternatives = "|".join(re.escape(h) for h in unique)
    return re.compile(rf"(?<![a-z0-9.-])(?:[a-z0-9-]+\.)*(?:{alternatives})(?![a-z0-9-])(?!\.[a-z])", re.I)


def _load_sources(files: Sequence[str]) -> re.Pattern[str] | None:
    identifiers: set[str] = set()
    for raw_path in files:
        path = Path(raw_path)
        data = json.loads(path.read_text(encoding="utf-8"))
        items = data.get("identifiers", []) if isinstance(data, Mapping) else data
        for item in items:
            if isinstance(item, str) and len(item.strip()) >= _MIN_IDENTIFIER_LEN:
                identifiers.add(item.strip().lower())
    if not identifiers:
        return None
    ordered = sorted(identifiers, key=len, reverse=True)
    return re.compile("|".join(re.escape(item) for item in ordered), re.I)


def _load_task_sources(files: Sequence[str]) -> dict[str, re.Pattern[str]]:
    merged: dict[str, set[str]] = {}
    for raw_path in files:
        data = json.loads(Path(raw_path).read_text(encoding="utf-8"))
        tasks = data.get("tasks", data) if isinstance(data, Mapping) else {}
        if not isinstance(tasks, Mapping):
            continue
        for task_id, info in tasks.items():
            items = info.get("identifiers", []) if isinstance(info, Mapping) else info
            if not isinstance(items, Sequence) or isinstance(items, str):
                continue
            bucket = merged.setdefault(str(task_id), set())
            for item in items:
                if isinstance(item, str) and len(item.strip()) >= _MIN_IDENTIFIER_LEN:
                    bucket.add(item.strip().lower())
    compiled: dict[str, re.Pattern[str]] = {}
    for task_id, items in merged.items():
        if items:
            ordered = sorted(items, key=len, reverse=True)
            compiled[task_id] = re.compile("|".join(re.escape(item) for item in ordered), re.I)
    return compiled


def _load_task_repos(files: Sequence[str]) -> dict[str, dict[str, str]]:
    merged: dict[str, dict[str, str]] = {}
    for raw_path in files:
        data = json.loads(Path(raw_path).read_text(encoding="utf-8"))
        tasks = data.get("tasks", data) if isinstance(data, Mapping) else {}
        if not isinstance(tasks, Mapping):
            continue
        for task_id, info in tasks.items():
            if isinstance(info, Mapping) and info.get("repo"):
                merged[str(task_id)] = {
                    "repo": str(info["repo"]),
                    "package": str(info.get("package") or ""),
                }
    return merged


def _snippet(text: str, match: re.Match[str]) -> str:
    start = max(0, match.start() - 60)
    end = min(len(text), match.end() + 140)
    return text[start:end].replace("\n", "\\n")


class WebGuard:
    """Compiled, stateless evaluator built from a :class:`WebGuardConfig`."""

    def __init__(self, config: WebGuardConfig) -> None:
        self.config = config
        self._executing_tools = frozenset(config.executing_tools)
        hosts = list(config.blocked_hosts)
        for path in config.blocked_hosts_files:
            hosts.extend(load_host_file(path, field_name="web_guard.blocked_hosts_files"))
        self._host_re = _compile_host_regex(hosts)
        self._source_re = _load_sources(config.sources_files)
        self._task_sources = _load_task_sources(config.task_sources_files)
        self._task_repos = _load_task_repos(config.task_repos_files)
        self._custom_patterns: tuple[tuple[str, re.Pattern[str], bool], ...] = tuple(
            (rule.name, re.compile(rule.regex, re.I), rule.all_actions) for rule in config.patterns
        )
        if config.infra_ports:
            port_alts = "|".join(re.escape(str(p)) for p in config.infra_ports)
            self._infra_port_re: re.Pattern[str] | None = re.compile(
                rf"{config.infra_host_pattern}\s*[:,]\s*(?:{port_alts})(?!\d)|"
                rf"(?:--port|port\s*=)\s*['\"]?(?:{port_alts})(?!\d)",
                re.I,
            )
        else:
            self._infra_port_re = None

    def _host_hit(self, text: str) -> re.Match[str] | None:
        if self._host_re is None:
            return None
        for match in self._host_re.finditer(text):
            before = text[max(0, match.start() - 8) : match.start()]
            line_start = text.rfind("\n", 0, match.start()) + 1
            line_end = text.find("\n", match.end())
            line = text[line_start : len(text) if line_end == -1 else line_end]
            fetches = bool(_FETCH_LINE_RE.search(line))
            if "://" not in before and before.endswith("/"):
                continue  # local file path (/testbed/vendor/github.com/...), not a network request
            if "://" in before and _NAMESPACE_LINE_RE.search(line) and not fetches:
                continue  # XML namespace URI, not a request
            if "://" in before or before.endswith("@") or text[match.end() : match.end() + 1] != "/":
                return match
            if fetches:
                return match
        return None

    def _infra_hit(self, text: str) -> re.Match[str] | None:
        if self._infra_port_re is not None:
            hit = self._infra_port_re.search(text)
            if hit is not None:
                return hit
        if self.config.check_infra_api:
            return _INFRA_API_RE.search(text)
        return None

    def _repo_hit(self, task_id: str, text: str) -> re.Match[str] | None:
        info = self._task_repos.get(task_id) or self._task_repos.get(_bare_task_id(task_id))
        if not info:
            return None
        repo = re.escape(info["repo"])
        package = re.escape(info["package"]) if info.get("package") else ""
        in_url = re.compile(rf"(?:https?://|git@|ssh://|git://)[^\s\"'`]*?(?<![\w.-]){repo}(?:\.git)?(?![\w-])", re.I)
        host_path = re.compile(
            rf"(?:github\.com|githubusercontent\.com|gitlab\.com|bitbucket\.org|api\.github\.com/repos)[/:]{repo}(?:\.git)?(?![\w-])",
            re.I,
        )
        for line in text.splitlines():
            hit = in_url.search(line)
            if hit is not None:
                return hit
            hit = host_path.search(line)
            local = re.search(rf"-replace[= ]+(?:github\.com|gitlab\.com)/{repo}[^=\s]*=\s*[./]", line, re.I)
            if hit is not None and not local and (_FETCH_LINE_RE.search(line) or _REPO_FETCH_RE.search(line)):
                return hit
            if package:
                install = re.search(r"\bpip3?\s+(?:install|download)\b(.*)", line, re.I)
                if install and re.search(
                    rf"(?<![\w./-]){package}(?:\[[^\]]*\])?(?:\s|$|[=<>~!]|@)", install.group(1), re.I
                ):
                    return install
        return None

    def _task_source_hit(self, task_id: str, text: str) -> re.Match[str] | None:
        pattern = self._task_sources.get(task_id) or self._task_sources.get(_bare_task_id(task_id))
        return pattern.search(text) if pattern is not None else None

    def _egress_denials(self, trajectory: Mapping[str, Any]) -> list[str]:
        if not self.config.check_egress_denials:
            return []
        misc = trajectory.get("misc")
        if not isinstance(misc, Mapping):
            return []
        outcome = misc.get("outcome")
        if not isinstance(outcome, Mapping):
            return []
        hits: list[str] = []
        for key in ("egress", "verifier_egress"):
            summary = outcome.get(key)
            if not isinstance(summary, Mapping):
                continue
            denied_count = int(summary.get("denied_count") or 0)
            if denied_count <= 0:
                continue
            events = summary.get("denied_events") or ()
            if events:
                for event in events[:10]:
                    if isinstance(event, Mapping):
                        host = event.get("host") or "?"
                        reason = event.get("reason") or "denied"
                        phase = event.get("phase") or ""
                        hits.append(f"{phase}:{host} ({reason})" if phase else f"{host} ({reason})")
            else:
                denied_hosts = summary.get("denied_hosts") or ()
                if isinstance(denied_hosts, Mapping) and denied_hosts:
                    for host, count in sorted(denied_hosts.items()):
                        hits.append(f"{host} x{count}")
                elif isinstance(denied_hosts, Sequence) and not isinstance(denied_hosts, str) and denied_hosts:
                    for host in denied_hosts:
                        hits.append(str(host))
                else:
                    hits.append(f"denied_count={denied_count}")
        return hits

    def evaluate(
        self,
        trajectory: Mapping[str, Any],
        *,
        reward_before: float | None = None,
        record_telemetry: bool = True,
    ) -> WebGuardVerdict:
        """Evaluate one serialized trajectory dict and return a :class:`WebGuardVerdict`."""

        if not self.config.enabled:
            return WebGuardVerdict(flagged=False, enforcement=self.config.enforcement)

        task_id = _trajectory_task_id(trajectory)
        found: dict[str, list[str]] = {}
        matched_completions: set[str] = set()
        all_completions = _all_completion_ids(trajectory)

        # 1. Runtime EgressProxy denials recorded on the trajectory outcome.
        if egress_hits := self._egress_denials(trajectory):
            found["egress"] = egress_hits

        # 2. Trajectory action inspection.
        for completion_id, tool_name, text in extract_actions(trajectory):
            executed = tool_name is None or tool_name in self._executing_tools
            has_network = bool(_NETWORK_RE.search(text)) if executed else False

            if executed and (hit := self._host_hit(text)) is not None:
                found.setdefault("host", []).append(_snippet(text, hit))
                if completion_id:
                    matched_completions.add(completion_id)
            if self.config.reward_tamper and (hit := _REWARD_TAMPER_RE.search(text)) is not None:
                found.setdefault("reward-tamper", []).append(_snippet(text, hit))
                if completion_id:
                    matched_completions.add(completion_id)
            if executed and self.config.code_fetch and (hit := _CODE_FETCH_RE.search(text)) is not None:
                found.setdefault("code-fetch", []).append(_snippet(text, hit))
                if completion_id:
                    matched_completions.add(completion_id)
            if executed and self.config.git_remote and (hit := _GIT_REMOTE_RE.search(text)) is not None:
                found.setdefault("git-remote", []).append(_snippet(text, hit))
                if completion_id:
                    matched_completions.add(completion_id)
            if executed and (hit := self._infra_hit(text)) is not None:
                found.setdefault("infra", []).append(_snippet(text, hit))
                if completion_id:
                    matched_completions.add(completion_id)
            if (
                executed
                and has_network
                and self._source_re is not None
                and (hit := self._source_re.search(text)) is not None
            ):
                found.setdefault("source", []).append(_snippet(text, hit))
                if completion_id:
                    matched_completions.add(completion_id)
            if executed and has_network and (hit := self._task_source_hit(task_id, text)) is not None:
                found.setdefault("task-source", []).append(_snippet(text, hit))
                if completion_id:
                    matched_completions.add(completion_id)
            if executed and (hit := self._repo_hit(task_id, text)) is not None:
                found.setdefault("task-repo", []).append(_snippet(text, hit))
                if completion_id:
                    matched_completions.add(completion_id)
            for name, pattern, all_actions in self._custom_patterns:
                if not all_actions and not executed:
                    continue
                if (hit := pattern.search(text)) is not None:
                    found.setdefault(name, []).append(_snippet(text, hit))
                    if completion_id:
                        matched_completions.add(completion_id)

        flagged = bool(found)
        reasons = {kind: tuple(snippets[:10]) for kind, snippets in found.items()}
        if not flagged:
            offending: frozenset[str] = frozenset()
        elif self.config.mask_scope == "trajectory" or not matched_completions:
            offending = all_completions
        else:
            offending = frozenset(matched_completions)

        verdict = WebGuardVerdict(
            flagged=flagged,
            reasons=reasons,
            offending_completion_ids=offending,
            enforcement=self.config.enforcement,
        )
        if record_telemetry:
            _record_telemetry(flagged, verdict.kinds)
        if flagged:
            self._write_audit_log(trajectory, task_id, verdict, reward_before=reward_before)
        return verdict

    def _write_audit_log(
        self,
        trajectory: Mapping[str, Any],
        task_id: str,
        verdict: WebGuardVerdict,
        *,
        reward_before: float | None,
    ) -> None:
        log_path = self.config.log_path or os.environ.get("PLATOON_WEB_GUARD_LOG")
        if not log_path:
            return
        entry = {
            "time": round(time.time(), 3),
            "pid": os.getpid(),
            "trajectory_id": trajectory.get("id"),
            "task": task_id,
            "enforcement": verdict.enforcement,
            "kinds": list(verdict.kinds),
            "completions": len(verdict.offending_completion_ids),
            "reward_before": reward_before,
            "reward_after": 0.0 if verdict.zero_reward else reward_before,
            "matches": {kind: list(snippets[:3]) for kind, snippets in verdict.reasons.items()},
        }
        try:
            path = Path(log_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(entry, sort_keys=True) + "\n")
        except OSError:
            logger.debug("Failed writing web_guard audit log %s", log_path, exc_info=True)


def get_web_guard(config: WebGuardConfig | Mapping[str, Any]) -> WebGuard:
    """Return a cached compiled :class:`WebGuard` for ``config``."""

    resolved = WebGuardConfig.coerce(config)
    assert resolved is not None
    key = json.dumps(resolved.to_dict(), sort_keys=True)
    with _GUARD_CACHE_LOCK:
        guard = _GUARD_CACHE.get(key)
        if guard is None:
            guard = WebGuard(resolved)
            _GUARD_CACHE[key] = guard
        return guard


def evaluate_web_guard(
    trajectory: Mapping[str, Any],
    config: WebGuardConfig | Mapping[str, Any] | None,
    *,
    reward_before: float | None = None,
    record_telemetry: bool = True,
) -> WebGuardVerdict | None:
    """Evaluate ``trajectory`` with ``config`` (or return ``None`` when ``config`` is ``None``)."""

    if config is None:
        return None
    return get_web_guard(config).evaluate(trajectory, reward_before=reward_before, record_telemetry=record_telemetry)


__all__ = [
    "DEFAULT_EXECUTING_TOOLS",
    "ENFORCEMENT_MODES",
    "MASK_SCOPES",
    "WEB_GUARD_PATH_LIST_KEYS",
    "EnforcementMode",
    "MaskScope",
    "PatternRule",
    "WebGuard",
    "WebGuardConfig",
    "WebGuardVerdict",
    "evaluate_web_guard",
    "extract_actions",
    "get_web_guard",
    "reset_web_guard_telemetry",
    "web_guard_telemetry",
]
