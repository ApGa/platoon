"""A TOML spec as the root of an episode program (``platoon.harness.spec_episode``): under any program but ``single``,
the program launches its entry's spec with ``ep.run(options=...)``, grades it with the spec's own failure rules, and
finalizes its collection as it would a function harness's.  On CPU: the real model gateway (``platoon.testing``'s toy
tokenizer under ``qwen3_instruct``, a scripted sampler), specs in a process-backed task sandbox.  Skipped until
``platoon.gateway`` is present."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from harness_fakes import FakeService

platoon_gateway = pytest.importorskip("platoon.gateway")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import tinker  # noqa: E402

import platoon as pt  # noqa: E402
from platoon.config_defs import RolloutConfig  # noqa: E402
from platoon.harness.rollout import HARNESS_MISC_KEY, EmbeddedGateway, run_harness_rollout  # noqa: E402
from platoon.harness.runner import HarnessRunner  # noqa: E402
from platoon.task import Task  # noqa: E402
from platoon.testing import TOY_MODEL_NAME, toy_tokenizer  # noqa: E402
from platoon.train.components import EnvironmentRoute  # noqa: E402

BASH_CALL = '<tool_call>\n{"name": "bash", "arguments": {"command": "echo 42 > answer.txt"}}\n</tool_call>'
# A spec that writes its effort where the task's grader reads its answer, and says it as its final message.
EFFORT_SPEC = """
[options.effort]
type = "str"
default = "low"
description = "What the harness writes"

[launch]
argv = ["sh", "-c", "printf %s {options.effort} > answer.txt; printf %s {options.effort} > {state_dir}/final.txt"]

[final_message]
file = "{state_dir}/final.txt"
"""


@dataclass
class ScriptedSampler:
    """Answers each ``sample_async`` with the next scripted completion text."""

    tokenizer: Any
    script: list[str] = field(default_factory=list)
    prompts: list[Any] = field(default_factory=list)

    async def sample_async(self, *, prompt, sampling_params, num_samples):
        self.prompts.append(prompt)
        tokens = self.tokenizer.encode(self.script.pop(0) + "<|im_end|>", add_special_tokens=False)
        logprobs = [-0.5] * len(tokens)
        if hasattr(tinker.types.SampleResponse, "model_validate"):
            sequence = {"stop_reason": "stop", "tokens": tokens, "logprobs": logprobs}
            return tinker.types.SampleResponse.model_validate({"sequences": [sequence], "type": "sample"})
        seq_obj = tinker.types.SampledSequence(
            stop_reason="stop",
            sequence_id=f"spec-{len(self.prompts)}",
            _tokens_list=tokens,
            _logprobs_list=logprobs,
        )
        return tinker.types.SampleResponse(sequences=[seq_obj])

    def sample(self, **kwargs):
        raise AssertionError("the gateway samples asynchronously")


@dataclass(frozen=True)
class Effort:
    effort: str = "high"


@pt.program("specroot-effort", options=Effort)
async def with_effort(ep: pt.EpisodeContext[Effort]) -> pt.Outcome:
    """Launches the entry's spec at the effort its options choose, keeping the entry's other harness options."""

    result = await ep.run(options={**ep.route.harness_options, "effort": ep.options.effort})
    ep.root.misc["run"] = {"status": result.status, "final_message": result.final_message, "error": result.error}
    return await ep.grade()


@pt.program("specroot-plain")
async def plain(ep: pt.EpisodeContext) -> pt.Outcome:
    result = await ep.run()
    ep.root.misc["run"] = {"status": result.status, "error": result.error}
    ep.root.misc["judge_base_url"] = ep.judge_endpoint().base_url  # the program's own judge, never the harness's
    return await ep.grade()


def halve(collection) -> None:
    for trajectory in collection.trajectories.values():
        trajectory.reward *= 0.5


@pt.program("specroot-shaped")
async def shaped(ep: pt.EpisodeContext) -> pt.Outcome:
    await ep.run()
    ep.add_finalizer(halve)
    return await ep.grade()


@pt.program("specroot-misuse")
async def misuse(ep: pt.EpisodeContext) -> pt.Outcome:
    """Records how each misuse of ``run`` is refused, then runs the root once and grades it."""

    refused = {}
    for name, call in (
        ("harness", lambda: ep.run("platoon-react")),
        ("goal", lambda: ep.run(goal="something else")),
    ):
        try:
            await call()
        except ValueError as exc:
            refused[name] = str(exc)
    await ep.run()
    try:
        await ep.run()
    except RuntimeError as exc:
        refused["again"] = str(exc)
    ep.root.misc["refused"] = refused
    return await ep.grade()


@pytest.fixture(scope="module")
def tokenizer():
    return toy_tokenizer()


@pytest.fixture
def policy(tokenizer):
    from tinker_cookbook.renderers import get_renderer

    sampler = ScriptedSampler(tokenizer)
    gateway = platoon_gateway.ModelGateway(
        sampler=sampler,
        renderer=get_renderer("qwen3_instruct", tokenizer),
        tokenizer=tokenizer,
        model_name=TOY_MODEL_NAME,
    )
    return gateway, sampler


@pytest.fixture(autouse=True)
def service_root(tmp_path):
    FakeService.root = tmp_path / "sandboxes"
    FakeService.sessions.clear()
    yield
    FakeService.sessions.clear()


def spec_file(tmp_path: Path, body: str) -> str:
    path = tmp_path / "spec.toml"
    path.write_text(f'name = "custom"\nversion = "1"\n{body}')
    return str(path)


def routed_task(harness: str, program: str, *, program_options=None, harness_options=None, **service_kwargs) -> Task:
    route = EnvironmentRoute(
        name="fake",
        service="harness_fakes:FakeService",
        service_kwargs=service_kwargs,
        harness=harness,
        harness_options=dict(harness_options or {}),
        program=program,
        program_options=dict(program_options or {}),
        resolve_task=True,
    )
    return route.attach(Task(id="train-0", max_steps=7))


async def run(tmp_path: Path, task: Task, gateway, **config) -> dict[str, Any]:
    rollout = RolloutConfig(output_dir=str(tmp_path / "out"), return_dict=True, verbose=False, **config)
    runner = HarnessRunner(
        logs_dir=tmp_path / "logs",
        state_root=tmp_path / "state",
        sandbox_state_root=str(tmp_path / "sandbox-state"),
        kill_grace_s=0.2,
    )
    collection = await run_harness_rollout(task, rollout, gateway=EmbeddedGateway(gateway), runner=runner)
    assert isinstance(collection, dict)
    (root,) = collection["trajectories"].values()
    return root


@pytest.mark.asyncio
@pytest.mark.parametrize(("effort", "reward"), [("high", 1.0), ("low", 0.0)])
async def test_a_program_launches_its_entrys_spec_with_the_options_it_chooses(tmp_path, policy, effort, reward):
    gateway, _ = policy
    task = routed_task(
        spec_file(tmp_path, EFFORT_SPEC), "specroot-effort", program_options={"effort": effort}, expect_text="high"
    )

    root = await run(tmp_path, task, gateway)

    assert root["misc"]["outcome"]["status"] == "scored" and root["reward"] == reward
    assert root["misc"]["run"] == {"status": "completed", "final_message": effort, "error": None}
    assert root["finish_message"] == effort
    harness = root["misc"][HARNESS_MISC_KEY]
    assert (harness["spec"], harness["program"]) == ("custom@1", "specroot-effort")
    assert harness["placement"] == "task_sandbox"
    assert harness["exit_code"] == 0 and harness["timed_out"] is False
    (session,) = FakeService.sessions
    assert session.graded == 1 and session.closed
    assert not gateway._agents_by_id  # every agent of the rollout was closed


@pytest.mark.asyncio
async def test_the_default_program_still_runs_a_spec_directly(tmp_path, policy):
    gateway, _ = policy

    root = await run(tmp_path, routed_task(spec_file(tmp_path, EFFORT_SPEC), "single", expect_text="low"), gateway)

    assert root["reward"] == 1.0  # the spec's default option
    assert "program" not in root["misc"][HARNESS_MISC_KEY]


@pytest.mark.asyncio
async def test_a_spec_root_calls_the_policy_through_the_gateway_and_the_program_opens_its_own_judge(tmp_path, policy):
    gateway, sampler = policy
    sampler.script = [BASH_CALL, "The answer is in answer.txt."]

    root = await run(tmp_path, routed_task("platoon-bash", "specroot-plain"), gateway)

    (session,) = FakeService.sessions
    assert (session.sandbox.workdir / "answer.txt").read_text().strip() == "42"
    assert root["reward"] == 1.0 and len(sampler.prompts) == 2 and len(root["steps"]) >= 1
    assert root["misc"]["run"] == {"status": "completed", "error": None}
    assert "/s/" in root["misc"]["judge_base_url"] and root["misc"]["judge_base_url"].endswith("/v1")
    assert root["misc"][HARNESS_MISC_KEY]["program"] == "specroot-plain"


@pytest.mark.asyncio
async def test_a_programs_finalizers_run_on_a_spec_roots_collection(tmp_path, policy):
    gateway, _ = policy

    task = routed_task(spec_file(tmp_path, EFFORT_SPEC), "specroot-shaped", expect_text="low")

    root = await run(tmp_path, task, gateway)

    assert root["reward"] == 0.5


@pytest.mark.asyncio
async def test_the_root_runs_once_its_own_spec_on_its_sessions_instruction(tmp_path, policy):
    gateway, _ = policy

    task = routed_task(spec_file(tmp_path, EFFORT_SPEC), "specroot-misuse", expect_text="low")

    root = await run(tmp_path, task, gateway)

    refused = root["misc"]["refused"]
    assert "cannot run 'platoon-react' instead" in refused["harness"]
    assert "takes no goal" in refused["goal"]
    assert refused["again"] == "The root agent runs once per episode"
    assert root["reward"] == 1.0  # the one run that happened, graded


@pytest.mark.asyncio
async def test_options_the_spec_does_not_take_end_the_rollout_as_a_config_error(tmp_path, policy):
    gateway, _ = policy
    task = routed_task(
        spec_file(tmp_path, EFFORT_SPEC), "specroot-effort", harness_options={"loudness": 3}, expect_text="high"
    )

    root = await run(tmp_path, task, gateway)

    outcome = root["misc"]["outcome"]
    assert outcome["status"] == "error" and outcome["failure_kind"] == "harness_config"
    assert "loudness" in outcome["reason"]
    assert root["misc"]["run"]["status"] == "error" and "loudness" in root["misc"]["run"]["error"]
    assert FakeService.sessions[0].graded == 0


@pytest.mark.asyncio
async def test_a_spec_root_that_times_out_ends_as_the_default_program_ends_it(tmp_path, policy):
    gateway, _ = policy
    harness = spec_file(tmp_path, '[launch]\nargv = ["sleep", "60"]\n')

    root = await run(tmp_path, routed_task(harness, "specroot-plain"), gateway, timeout=1)

    outcome = root["misc"]["outcome"]
    assert outcome["status"] == "timeout" and outcome["reason"] == "agent_timeout"
    assert root["misc"]["run"]["status"] == "timeout"
    assert root["misc"][HARNESS_MISC_KEY]["timed_out"] is True and FakeService.sessions[0].graded == 0
