"""Run one ``platoon-harness`` team session inside a task sandbox.

This script runs under the toolchain's Python inside the task sandbox, so it imports only the Python standard library
and ``platoon_harness`` (0.2+): never ``platoon`` or ``aiohttp``.

The host stages this script and a JSON config file (containing no secrets) in a scratch directory inside the sandbox,
and passes the root agent's API key only via the ``PLATOON_HARNESS_API_KEY`` environment variable, which this script
pops from ``os.environ`` into a :class:`~platoon_harness.config.Secret` before starting any harness process.

Every agent admitted by :class:`SandboxAuthority` receives a :class:`~platoon_harness.runtime.Gateway` with
``in_environment=True`` and ``environment_path`` set to the image's original ``PATH`` (captured before prepending the
toolchain's ``bin`` directory), so harnesses keep their own coding tools while model commands resolve binaries from
the task image.  Non-entry agents (spawned children and multi-start peers) are minted through Platoon's gateway
(``POST /v1/platoon/agents``) under their parent's key so each gets its own bearer and trajectory.

Before exiting (including on error or ``SIGTERM``), the session folder is archived with Python's ``tarfile`` module
(no ``tar`` binary required in the image) so the host can import it into ``PLATOON_HARNESS_HOME`` for grading,
reward producers and finalization.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import re
import secrets
import shutil
import signal
import sys
import tarfile
import urllib.error
import urllib.request
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from platoon_harness import Refused, Session, Team
from platoon_harness.config import Secret
from platoon_harness.drivers import DriverError
from platoon_harness.kernel import GIST_LIMIT
from platoon_harness.runtime import Admission, AgentOutcome, AgentRef, Gateway, SpawnRequest

PRINCIPAL = "program:platoon"
EPISODE = "task"
BUDGET_STOP_PREFIX = "platoon-budget-stop-"
API_KEY_ENV = "PLATOON_HARNESS_API_KEY"
ENVIRONMENT_PATH_ENV = "PLATOON_HARNESS_ENVIRONMENT_PATH"

RUN_STATUS: Mapping[str, str] = {
    "finished": "completed",
    "retired": "completed",
    "cancelled": "cancelled",
    "lost": "error",
    "failed": "error",
}

_PATH = re.compile(r"(?:/s/(?P<key>[^/]+))?/(?:v1|mcp)")
# Never route loopback gateway calls through HTTP(S)_PROXY variables the task image may set.
_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def normalize(url: str, key: str, field: str) -> tuple[str, Secret]:
    """The origin and bearer of a gateway URL with path ``/v1`` or ``/mcp``, bare or after ``/s/<key>``."""

    try:
        parts = urlsplit(url)
        user = parts.username is not None or parts.password is not None
    except ValueError:
        raise ValueError(f"{field} is no URL") from None
    path = _PATH.fullmatch(parts.path)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError(f"{field} has no http origin")
    if user:
        raise ValueError(f"{field} holds a user, and a gateway's credential is its bearer alone")
    if parts.query or parts.fragment:
        raise ValueError(f"{field} holds a query or a fragment, which no gateway URL has")
    if path is None:
        raise ValueError(f"{field} has a path other than /v1 or /mcp")
    if path["key"] is not None and not secrets.compare_digest(path["key"], key):
        raise ValueError(f"{field} holds another key than its agent's")
    return f"{parts.scheme}://{parts.netloc}", Secret(key)


def _http_json(
    method: str, origin: str, path: str, key: Secret, body: Any, *, expect: int, what: str
) -> dict[str, Any]:
    """One HTTP JSON request to the gateway under ``key``, never retried, naming ``what`` and status on refusal."""

    data = None if body is None else json.dumps(body).encode("utf-8")
    headers = {"Authorization": f"Bearer {key.reveal()}"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(f"{origin}{path}", data=data, headers=headers, method=method)
    try:
        with _NO_PROXY_OPENER.open(request, timeout=60) as response:
            status = response.status
            raw = response.read()
    except urllib.error.HTTPError as error:
        raise DriverError(f"{what} answered {error.code}") from None
    except (urllib.error.URLError, OSError) as error:
        raise DriverError(f"{what} gave no answer ({type(error).__name__})") from None
    if status != expect:
        raise DriverError(f"{what} answered {status}")
    try:
        reply = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        raise DriverError(f"{what} answered {expect} with no JSON") from None
    if not isinstance(reply, dict):
        raise DriverError(f"{what} answered {expect} with no JSON object")
    return reply


class SandboxAuthority:
    """Admits every agent of an in-sandbox session to Platoon's gateway over HTTP with ``in_environment=True``."""

    def __init__(
        self,
        *,
        origin: str,
        root_key: Secret,
        root_model: str,
        root_agent_id: str,
        entry: str | None,
        compaction_headers: Mapping[str, str],
        tools: str | None = None,
        environment_path: str | None = None,
    ) -> None:
        self._origin = origin
        self._root_key = root_key
        self._root_model = root_model
        self._root_agent_id = root_agent_id
        self._entry = entry
        self._headers = dict(compaction_headers)
        self._tools = tools
        self._environment_path = environment_path
        self._admitted: dict[str, Admission] = {}
        self._ends: dict[str, asyncio.Future[AgentOutcome]] = {}
        self._closes: dict[str, asyncio.Future[bool]] = {}

    async def admit(self, spawn: SpawnRequest) -> Admission:
        if spawn.resumed:
            return await self._resumed(spawn.agent)
        parent = spawn.parent.removeprefix("agent:") if spawn.parent and spawn.parent.startswith("agent:") else None
        if spawn.parent is None and spawn.agent == self._entry:
            gateway = self._gateway(self._root_key, self._root_model)
            agent_id = self._root_agent_id
        else:
            minting = self._root_key if parent not in self._admitted else self._bearer(parent)
            gateway, agent_id = await self._minted(spawn, minting)
        admission = Admission(token=Secret(secrets.token_urlsafe(32)), access=gateway, backend={"agent_id": agent_id})
        self._admitted[spawn.agent] = admission
        return admission

    async def finish(self, agent: AgentRef, outcome: AgentOutcome) -> None:
        ended = self._end(agent.agent)
        if not ended.done():
            ended.set_result(outcome)

    async def ended(self, agents: Iterable[str]) -> dict[str, AgentOutcome]:
        return {agent: await self._trained(agent) for agent in agents}

    def closing(self, agent: str) -> asyncio.Future[bool]:
        close = self._closes[agent] = asyncio.get_running_loop().create_future()
        return close

    async def _trained(self, agent: str) -> AgentOutcome:
        outcome = await self._end(agent)
        close = self._closes.get(agent)
        if outcome.status == "cancelled" and close is not None and not await close:
            return outcome.model_copy(update={"status": "retired"})
        return outcome

    def _end(self, agent: str) -> asyncio.Future[AgentOutcome]:
        if agent not in self._ends:
            self._ends[agent] = asyncio.get_running_loop().create_future()
        return self._ends[agent]

    def _bearer(self, agent: str) -> Secret:
        access = self._admitted[agent].access
        assert isinstance(access, Gateway)
        return access.bearer

    async def _minted(self, spawn: SpawnRequest, key: Secret) -> tuple[Gateway, str]:
        body = {"role": spawn.role, "goal": spawn.goal}
        reply = await self._ask("POST", "/v1/platoon/agents", key, body, expect=201, what="the mint")
        minted = reply.pop("api_key", None)
        if not isinstance(minted, str) or not minted:
            raise DriverError("the mint's 201 has no api_key")
        bearer, agent_id, base_url = Secret(minted), reply.get("agent_id"), reply.get("base_url")
        if not isinstance(agent_id, str) or not agent_id:
            raise DriverError("the mint's 201 has no agent_id")
        if not isinstance(base_url, str):
            raise DriverError("the mint's 201 has no base_url")
        if normalize(base_url, bearer.reveal(), "the mint's base_url")[0] != self._origin:
            raise DriverError("the mint's base_url is at another origin than its parent's")
        return self._gateway(bearer, await self._model(bearer)), agent_id

    async def _resumed(self, agent: str) -> Admission:
        admitted = self._admitted.get(agent)
        if admitted is None:
            raise DriverError(f"{agent} was never admitted here, and a harness that comes back is never minted")
        assert isinstance(admitted.access, Gateway)
        await self._model(admitted.access.bearer)
        return admitted.model_copy(update={"token": Secret(secrets.token_urlsafe(32))})

    async def _model(self, bearer: Secret) -> str:
        listed = await self._ask("GET", "/v1/models", bearer, None, expect=200, what="the gateway's models")
        models = listed.get("data")
        if not isinstance(models, list) or not models or not isinstance(models[0], dict):
            raise DriverError("the gateway's models name no model")
        model = models[0].get("id")
        if not isinstance(model, str) or not model:
            raise DriverError("the gateway's models name no model")
        return model

    async def _ask(self, method: str, path: str, key: Secret, body: Any, *, expect: int, what: str) -> dict[str, Any]:
        return await asyncio.to_thread(_http_json, method, self._origin, path, key, body, expect=expect, what=what)

    def _gateway(self, bearer: Secret, model: str) -> Gateway:
        return Gateway(
            origin=self._origin,
            bearer=bearer,
            model=model,
            tools=self._tools,
            compaction_headers=self._headers,
            in_environment=True,
            environment_path=self._environment_path,
        )


async def _retire_once_stopped(session: Session) -> None:
    stopped: set[str | None] = set()
    async for event in session.events(match="turn/*", follow=True):
        if event.type == "model.called" and (event.data["call_id"] or "").startswith(BUDGET_STOP_PREFIX):
            stopped.add(event.agent)
        elif event.type == "turn.ended" and event.agent in stopped:
            try:
                await session.retire(f"@{event.agent}")
            except Refused as refused:
                if refused.refusal.code != "conflict":
                    raise


async def _end_every_agent(session: Session, authority: SandboxAuthority) -> None:
    for row in sorted(await session.agents(), key=lambda row: row["depth"], reverse=True):
        if row["state"] == "ended":
            continue
        agent = row["agent"]
        try:
            await session.retire(f"@{agent}")
        except Refused as refused:
            if refused.refusal.code != "conflict":
                raise
            close, under_way = authority.closing(agent), True
            try:
                await session.cancel_agent(f"@{agent}")
                under_way = await _turn_under_way(session, agent)
            except Refused as ended:
                if ended.refusal.code != "conflict":
                    raise
            finally:
                close.set_result(under_way)


async def _turn_under_way(session: Session, agent: str) -> bool:
    (end,) = [event async for event in session.events(streams=[f"agent/{agent}"]) if event.type == "agent.ended"]
    return end.turn is not None


def _report(ends: Mapping[str, AgentOutcome], entry: str | None) -> dict[str, Any]:
    if entry is not None:
        outcome = ends[entry]
        status = RUN_STATUS[outcome.status]
        error = None if status == "completed" else f"{entry} ended {outcome.status}"
        return {"status": status, "final_message": outcome.report, "error": error}
    failed = sorted(agent for agent, outcome in ends.items() if outcome.status in ("lost", "failed"))
    if failed:
        return {"status": "error", "final_message": None, "error": f"{', '.join(failed)} ended lost or failed"}
    return {"status": "completed", "final_message": None, "error": None}


def _prepare_home(home: Path, conformance_dir: Path | None) -> None:
    """Create ``home`` private to this user and place any build conformance results into ``home/conformance``."""

    home.mkdir(mode=0o700, parents=True, exist_ok=True)
    home.chmod(0o700)
    if conformance_dir is None or not conformance_dir.is_dir():
        return
    target = home / "conformance"
    if target.exists():
        return
    target.mkdir(mode=0o700, parents=True, exist_ok=True)
    for src in sorted(conformance_dir.glob("*.json")):
        if src.is_file():
            shutil.copy2(src, target / src.name)


def _pack_session(session_dir: Path, archive: Path) -> None:
    """Archive ``session_dir`` (regular files and directories only) into ``archive`` without needing ``tar``."""

    if not session_dir.is_dir():
        return
    tmp = archive.with_suffix(".tar.tmp")
    with tarfile.open(tmp, "w") as tar:
        for root_str, dirs, files in os.walk(session_dir, followlinks=False):
            root_path = Path(root_str)
            rel_dir = root_path.relative_to(session_dir)
            for name in sorted(dirs):
                entry = root_path / name
                if entry.is_symlink():
                    continue
                tar.add(entry, arcname=str(rel_dir / name), recursive=False)
            for name in sorted(files):
                entry = root_path / name
                if entry.is_symlink() or not entry.is_file():
                    continue
                tar.add(entry, arcname=str(rel_dir / name), recursive=False)
    tmp.replace(archive)


def _write_result(path: Path, payload: Mapping[str, Any]) -> None:
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(dict(payload)), encoding="utf-8")
    tmp.replace(path)


async def _run(
    config: Mapping[str, Any],
    *,
    root_key: Secret,
    environment_path: str | None,
    home: Path,
    conformance_dir: Path | None,
) -> dict[str, Any]:
    team = Team.model_validate_json(config["team_json"])
    _prepare_home(home, conformance_dir)
    os.environ["PLATOON_HARNESS_HOME"] = str(home)

    entry = config.get("entry")
    starting = team.recipients()
    authority = SandboxAuthority(
        origin=config["origin"],
        root_key=root_key,
        root_model=config["model"],
        root_agent_id=config["root_agent_id"],
        entry=entry,
        compaction_headers=config.get("compaction_headers") or {},
        tools=config.get("tools"),
        environment_path=environment_path,
    )
    try:
        session = await Session.start(
            team,
            name=config["session_name"],
            principal=PRINCIPAL,
            authority=authority,
            cwd=Path.cwd(),
            root=home,
            trainable=True,
        )
    except Exception as refusal:
        return {
            "status": "error",
            "final_message": None,
            "error": f"the session refused to start: {refusal}",
            "refusal": str(refusal),
            "refusal_type": type(refusal).__name__,
        }

    async with session:
        await session.open_episode(EPISODE)
        text = config["instruction"]
        gist, body = (text, None) if len(text) <= GIST_LIMIT else (f"{text[: GIST_LIMIT - 1]}…", text)
        for agent in starting:
            await session.send(agent, gist, body=body)
        async with asyncio.TaskGroup() as tasks:
            retiring = tasks.create_task(_retire_once_stopped(session))
            await session.settled()
            retiring.cancel()
        await _end_every_agent(session, authority)
        rows = await session.agents()
        said = [row["said"] for row in rows if f"@{row['agent']}" in starting and row["said"] is not None]
        await session.close_episode(based_on=said)
        if (await session.status())["state"] == "open":
            await session.close()
        ends = await authority.ended(row["agent"] for row in rows)
    return _report(ends, entry)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run a platoon-harness session inside a task sandbox.")
    parser.add_argument("--config", required=True, help="Path to the session config JSON (contains no secrets).")
    parser.add_argument("--toolchain", required=True, help="Path to the read-only toolchain inside the sandbox.")
    args = parser.parse_args(argv)

    raw_key = os.environ.pop(API_KEY_ENV, None)
    if not raw_key:
        print(f"{API_KEY_ENV} is required", file=sys.stderr)
        return 2
    root_key = Secret(raw_key)
    environment_path = os.environ.pop(ENVIRONMENT_PATH_ENV, None)

    config_path = Path(args.config).resolve()
    state_dir = config_path.parent
    config = json.loads(config_path.read_text(encoding="utf-8"))
    home = state_dir / "home"
    conformance_dir = Path(args.toolchain) / "conformance"
    session_dir = home / "sessions" / config["session_name"]
    archive = state_dir / "session.tar"
    result_file = state_dir / "result.json"

    async def runner() -> dict[str, Any]:
        task = asyncio.current_task()
        assert task is not None
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGTERM, signal.SIGINT):
            with contextlib.suppress(NotImplementedError):
                loop.add_signal_handler(sig, task.cancel)
        return await _run(
            config,
            root_key=root_key,
            environment_path=environment_path,
            home=home,
            conformance_dir=conformance_dir,
        )

    result: dict[str, Any] = {"status": "error", "final_message": None, "error": "session runner did not finish"}
    try:
        result = asyncio.run(runner())
    except BaseException as exc:
        if isinstance(exc, (KeyboardInterrupt, asyncio.CancelledError)):
            result = {"status": "cancelled", "final_message": None, "error": "session cancelled"}
        else:
            result = {
                "status": "error",
                "final_message": None,
                "error": f"session runner failed: {type(exc).__name__}: {exc}",
            }
    finally:
        with contextlib.suppress(Exception):
            _pack_session(session_dir, archive)
        with contextlib.suppress(Exception):
            _write_result(result_file, result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
