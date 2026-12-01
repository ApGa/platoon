"""The episode a program runs over a TOML harness spec's root: :class:`SpecEpisode`.

An environment whose harness is a TOML spec runs it directly under the default program, ``single``, as it always did
(:func:`platoon.harness.rollout.run_harness_rollout`).  Under any other program, the rollout prepares the spec's run
before the session opens, as it does for ``single``: its toolchain, its sandbox needs and the gateway's socket. It
then hands the program this episode, whose root is the spec:

* ``ep.run(options=...)`` launches the spec once, with the given ``harness_options`` in place of the entry's (as for a
  function harness: a program that wants to keep the entry's merges them, ``{**ep.route.harness_options, ...}``), and
  returns an ``AgentResult`` of how it ended (``ep.harness_result`` holds the runner's own result).  The spec checks
  the options; options it does not take end the rollout as a ``harness_config`` error, as for ``single``.
  ``harness=`` may only name the entry's own spec, whose toolchain and needs were prepared before the session
  opened, and ``goal=`` is refused: a spec reads the session's instruction.
* ``ep.grade()`` grades with the spec's own failure rules: a launch that could not run, a timeout, a crash, a step
  budget the gateway enforced or an overflowed context window ends as ``single`` ends it.
* The rest is a program's usual context: ``ep.options``, ``ep.judge_endpoint()`` (the program's own judge, which
  the harness's key can never reach), ``ep.add_finalizer``, ``ep.snapshot`` and ``ep.draw``.  A spec spawns no
  subagents, so ``behavior_judge`` judges nothing; ``tool_transform`` rewrites the root's MCP tool listing when the
  spec takes the env's tools over MCP.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from platoon.harness.agent import AgentResult
from platoon.programs import Episode

if TYPE_CHECKING:
    from platoon.envs.service import Outcome
    from platoon.harness.runner import HarnessResult
    from platoon.harness.spec import HarnessSpec


@dataclass(frozen=True)
class SpecLaunch:
    """How one launch of a spec ended: the runner's result, or the outcome of a launch that could not run (a
    setup, config or unexpected error), and where it ran."""

    result: HarnessResult | None
    failed: Outcome | None
    placement: str


# Launches the spec with ``options`` (and the root's MCP endpoint, or None), and how it ended.
Launcher = Callable[[Mapping[str, Any], "str | None"], Awaitable[SpecLaunch]]
# The outcome of a launch that ran: the spec's failure rules, then the session's grade.
Judge = Callable[["HarnessResult"], Awaitable["Outcome"]]


class SpecEpisode(Episode):
    """The :class:`~platoon.programs.EpisodeContext` of a program whose route's harness is a TOML spec (see the
    module docstring).  ``launch`` and ``judge`` are the rollout's: what ``single`` runs, split at the grade."""

    def __init__(
        self,
        *,
        spec: HarnessSpec,
        launch: Launcher,
        judge: Judge,
        serve_tools: Callable[[Callable[..., Any] | None], "str | None"],
        **episode: Any,
    ) -> None:
        super().__init__(**episode)
        self.spec = spec
        self._launch = launch
        self._judge_launch = judge
        self._serve_tools = serve_tools
        self.launched: SpecLaunch | None = None

    @property
    def harness_result(self) -> HarnessResult | None:
        """The runner's result of the root's launch: its exit code, final message, whether it timed out, its logs;
        None before :meth:`run`, and for a launch that could not run."""

        return None if self.launched is None else self.launched.result

    @property
    def placement(self) -> str:
        """Where the root ran (``local`` or ``task_sandbox``), else where the entry places it."""

        return self.route.placement if self.launched is None else self.launched.placement

    async def run(
        self,
        harness: str | None = None,
        *,
        goal: str | None = None,
        options: Mapping[str, Any] | None = None,
    ) -> AgentResult:
        from platoon.harness.registry import get_harness

        if self.launched is not None or self.root_result is not None:
            raise RuntimeError("The root agent runs once per episode")
        if harness is not None and get_harness(harness).ref != self.spec.ref:
            raise ValueError(
                f"The root of this episode is its entry's TOML spec {self.spec.ref}, whose toolchain and sandbox "
                f"needs were prepared before its session opened; run() cannot run {harness!r} instead"
            )
        if goal is not None:
            raise ValueError(f"TOML spec {self.spec.ref} works on its session's instruction; run() takes no goal")
        self.harness_ref = self.spec.ref
        mcp_url = self._serve_tools(self.tool_transform) if self.spec.mcp.enabled else None
        self.launched = await self._launch(self.route.harness_options if options is None else options, mcp_url)
        self.root_result = self._agent_result(self.launched)
        return self.root_result

    async def grade(self) -> Outcome:
        """Grade with the spec's failure rules (as ``single`` does): a launch that could not run is its error, a
        timeout or a crash follows the entry's ``on_harness_exit``, and the rest is the session's grade."""

        if self.launched is None:
            from platoon.harness.inline import grade_session

            return await grade_session(self.session)
        if self.launched.failed is not None:
            return self.launched.failed
        assert self.launched.result is not None
        return await self._judge_launch(self.launched.result)

    def _agent_result(self, launched: SpecLaunch) -> AgentResult:
        if launched.failed is not None:
            return AgentResult("error", error=launched.failed.reason)
        result = launched.result
        assert result is not None
        if result.timed_out:
            return AgentResult("timeout", final_message=result.final_message, error="agent_timeout")
        if self.spec.exit_status(result.exit_code) == "error":
            error = f"{self.spec.ref} exited with code {result.exit_code}"
            return AgentResult("error", final_message=result.final_message, error=error)
        return AgentResult("completed", final_message=result.final_message)


__all__ = ["SpecEpisode", "SpecLaunch"]
