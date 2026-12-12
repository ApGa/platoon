"""A gateway that serves several policies (``ModelGateway.serve_policies``): each agent samples one policy for its whole
life, its role's (a root agent's too, opened with its entry's root role), else the default, which a root agent of the
role ``policy`` samples whatever that role is bound to, and its calls render, sample and parse in that policy's
runtime, with that policy's tokenizer.  Converted with the rollout's policies, only the trained policy's agents make
datums, each stamped with its own policy's version, while the frozen policy's agents keep their rewards and tags.  Code
the policy runs mints no judge agent, so it never samples a frozen judge through one."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field

import openai
import pytest
from gateway_fakes import Completion
from test_gateway_budget import post

from platoon.gateway.core import ChatRequest, ModelGateway
from platoon.gateway.server import GatewayServer
from platoon.gateway.trace import build_trajectory_collection
from platoon.task import Task
from platoon.testing import ScriptedPolicy, make_gateway, toy_tokenizer
from platoon.utils.judges import JUDGE_ROLE
from platoon.utils.tinker_data_processing import RolloutPolicies, get_train_data_for_trajectory_collection

TASK = Task(goal="Count the keys", id="vault-1")
# A word the helper's tokenizer has one token for, and the main policy's spells out byte by byte.
WORD = "Counting"


@dataclass
class Outcome:
    """Mirrors ``platoon.envs.service.Outcome``."""

    status: str
    rewards: dict[str, float] = field(default_factory=dict)
    primary: str = "reward"
    reason: str | None = None

    @property
    def reward(self) -> float | None:
        return self.rewards.get(self.primary) if self.status == "scored" else None


def helper_tokenizer():
    """The toy tokenizer with one more token: another tokenizer, which encodes :data:`WORD` as one id."""

    from transformers import PreTrainedTokenizerFast

    from platoon.testing.tokenizer import EOS_TOKEN, PAD_TOKEN, TOY_TOKENIZER_DIR

    tokenizer = PreTrainedTokenizerFast(
        tokenizer_file=str(TOY_TOKENIZER_DIR / "tokenizer.json"), eos_token=EOS_TOKEN, pad_token=PAD_TOKEN
    )
    tokenizer.add_tokens([WORD])
    return tokenizer


@pytest.fixture
def served() -> tuple[ModelGateway, ScriptedPolicy, ScriptedPolicy]:
    """A gateway of policy ``main`` that also serves ``helper``, of another tokenizer, to the agents of role
    ``counter``."""

    main_policy = ScriptedPolicy(lambda prompt: "main answers", tokenizer=toy_tokenizer())
    helper_policy = ScriptedPolicy(lambda prompt: f"{WORD} done", tokenizer=helper_tokenizer())
    gateway, helper = make_gateway(main_policy), make_gateway(helper_policy)
    gateway.model_name, helper.model_name = "main-model", "helper-model"
    gateway.serve_policies("main", runtimes={"helper": helper}, roles={"counter": "helper"})
    return gateway, main_policy, helper_policy


@pytest.fixture
def judged() -> tuple[ModelGateway, ScriptedPolicy, ScriptedPolicy]:
    """A gateway of policy ``main`` that also serves a frozen ``judge`` to the agents of role ``judge``, as
    ``agents.roles.judge.policy`` binds it."""

    main_policy, judge_policy = ScriptedPolicy(lambda prompt: "main answers"), ScriptedPolicy(lambda prompt: "PASS")
    gateway, judge = make_gateway(main_policy), make_gateway(judge_policy)
    gateway.model_name, judge.model_name = "main-model", "judge-model"
    gateway.serve_policies("main", runtimes={"judge": judge}, roles={JUDGE_ROLE: "judge"})
    return gateway, main_policy, judge_policy


def chat(gateway: ModelGateway, agent, text: str):
    return asyncio.run(gateway.chat(agent, ChatRequest.from_params([{"role": "user", "content": text}], {})))


def test_each_agent_samples_its_role_s_policy_for_life(served):
    gateway, main_policy, helper_policy = served
    interactions: dict = {}
    root = gateway.open_agent(rollout_id="r", trajectory_id="root", interactions=interactions)
    counter = gateway.open_subagent(root, role="counter", goal="count")
    other = gateway.open_subagent(root, role="subagent", goal="other")
    minted = gateway.mint_subagent(root, role="counter")

    # A root agent of the role policy samples the default; a child its role's, else the default.
    assert [agent.policy for agent in (root, counter, other, minted)] == ["main", "helper", "main", "helper"]
    replies = [chat(gateway, agent, f"{WORD} please") for agent in (root, counter, other, minted)]

    assert [reply.model for reply in replies] == ["main-model", "helper-model", "main-model", "helper-model"]
    assert [reply.policy for reply in replies] == ["main", "helper", "main", "helper"]
    # The tree's one map of interactions, which a program trains on, names each call's policy.
    assert [interactions[reply.call_id].policy for reply in replies] == ["main", "helper", "main", "helper"]
    assert len(main_policy.calls) == 2 and len(helper_policy.calls) == 2
    # Each policy's calls are rendered with its own tokenizer: only the helper's has one token for the word.
    word = helper_policy.tokenizer.convert_tokens_to_ids(WORD)
    assert all(word in call.prompt.to_ints() for call in helper_policy.calls)
    assert all(word not in call.prompt.to_ints() for call in main_policy.calls)
    assert gateway.budget_stop(counter).model == "helper-model"


def test_a_root_of_a_bound_role_samples_that_role_s_policy_and_a_root_of_the_role_policy_the_default(served):
    """A root opened with its entry's root role samples, for its whole life, the policy its role is bound to, renders
    with that policy's tokenizer and is recorded under it; a root of an unbound role samples the default, and so does
    a root of the role policy, whatever that role is bound to: such a binding reaches only a subagent of the role."""

    gateway, main_policy, helper_policy = served
    # agents.roles.policy.policy: helper, beside the fixture's counter.
    gateway.serve_policies(
        "main", runtimes={"helper": gateway.runtime("helper")}, roles={"counter": "helper", "policy": "helper"}
    )
    interactions: dict = {}
    counter = gateway.open_agent(rollout_id="r", trajectory_id="counter", interactions=interactions, role="counter")
    unbound = gateway.open_agent(rollout_id="s", trajectory_id="unbound", interactions=interactions, role="solver")
    plain = gateway.open_agent(rollout_id="t", trajectory_id="plain", interactions=interactions)
    minted = gateway.mint_subagent(plain, role="policy")

    assert [agent.role for agent in (counter, unbound, plain, minted)] == ["counter", "solver", "policy", "policy"]
    assert [agent.policy for agent in (counter, unbound, plain, minted)] == ["helper", "main", "main", "helper"]
    replies = [chat(gateway, agent, f"{WORD} please") for agent in (counter, unbound, plain, minted)]
    assert [reply.model for reply in replies] == ["helper-model", "main-model", "main-model", "helper-model"]
    assert [interactions[reply.call_id].policy for reply in replies] == ["helper", "main", "main", "helper"]
    word = helper_policy.tokenizer.convert_tokens_to_ids(WORD)
    assert len(helper_policy.calls) == 2 and all(word in call.prompt.to_ints() for call in helper_policy.calls)
    assert len(main_policy.calls) == 2
    collection = build_trajectory_collection(gateway.agents("r"), task=TASK, outcome=Outcome("scored", {"reward": 1}))
    assert collection.trajectories["counter"].misc["agent"] == {
        "agent_id": counter.agent_id,
        "role": "counter",
        "policy": "helper",
    }


def test_a_gateway_of_one_policy_records_no_policy(make_gateway, sampler):
    gateway = make_gateway()
    sampler.script = [Completion("Hello.")]
    interactions: dict = {}
    agent = gateway.open_agent(rollout_id="r", trajectory_id="root", interactions=interactions)
    child = gateway.open_subagent(agent, role="counter")

    assert (agent.policy, child.policy, gateway.runtime(None)) == (None, None, gateway)
    reply = chat(gateway, agent, "hello")
    assert interactions[reply.call_id].policy is None
    collection = build_trajectory_collection(gateway.agents("r"), task=TASK, outcome=Outcome("scored", {"reward": 1}))
    assert all("policy" not in trajectory.misc["agent"] for trajectory in collection.trajectories.values())


def test_only_the_trained_policy_s_agents_make_datums_each_stamped_with_its_version(served):
    gateway, _, _ = served
    interactions: dict = {}
    root = gateway.open_agent(rollout_id="r", trajectory_id="root", interactions=interactions)
    counter = gateway.open_subagent(root, role="counter", goal="count")
    chat(gateway, root, "start")
    chat(gateway, counter, "count")
    chat(gateway, root, "finish")
    collection = build_trajectory_collection(gateway.agents("r"), task=TASK, outcome=Outcome("scored", {"reward": 1}))
    trajectories = collection.to_dict()
    assert [trajectory["misc"]["agent"]["policy"] for trajectory in trajectories["trajectories"].values()] == [
        "main",
        "helper",
    ]

    result = get_train_data_for_trajectory_collection(
        trajectory_collection=trajectories,
        interactions=interactions,
        task_id="vault-1",
        checkpoint_version=99,  # not read: each policy's own version is
        tag_datums=True,
        policies=RolloutPolicies(default="main", versions={"main": 3, "helper": 0}, trained=frozenset({"main"})),
    )

    assert result.datums and set(result.datum_trajectories or ()) == {root.trajectory_id}
    assert {int(datum.loss_fn_inputs["checkpoint_version"].to_torch()[0]) for datum in result.datums} == {3}
    tags = {tag.trajectory_id: tag for tag in result.agents or ()}
    assert (tags[root.trajectory_id].policy, tags[counter.trajectory_id].policy) == ("main", "helper")
    assert tags[counter.trajectory_id].reward is not None  # its reward still reaches credit
    assert result.num_policy_excluded_datums > 0  # the helper's datums, excluded from training


def test_each_call_records_its_own_policy_s_version_and_only_the_trained_rows_are_masked(served):
    """The per-datum stale filter (RFC 0020's P5) in a rollout of several policies: each call records the version of
    the runtime that sampled it, not the default policy's; the frozen policy's agents make no datums, so they give no
    own versions either; and the trained policy's datums, stamped with their own, are the rows the filter masks."""

    import platoon.train.tinker  # noqa: F401  (resolves the package's import cycle first)
    from platoon.train.step.staleness import StaleFilter, datum_version

    gateway, _, _ = served
    helper = gateway.runtime("helper")
    gateway.version, helper.version = 4, 0  # main's published version; the frozen helper's never moves
    interactions: dict = {}
    root = gateway.open_agent(rollout_id="r", trajectory_id="root", interactions=interactions)
    counter = gateway.open_subagent(root, role="counter", goal="count")
    first = chat(gateway, root, "start")
    counted = chat(gateway, counter, "count")
    gateway.version = 6  # the trainer published twice while the rollout ran
    last = chat(gateway, root, "finish")
    assert [interactions[reply.call_id].version for reply in (first, counted, last)] == [4, 0, 6]

    collection = build_trajectory_collection(gateway.agents("r"), task=TASK, outcome=Outcome("scored", {"reward": 1}))
    result = get_train_data_for_trajectory_collection(
        trajectory_collection=collection.to_dict(),
        interactions=interactions,
        task_id="vault-1",
        checkpoint_version=99,  # not read: each policy's own version is
        tag_datums=True,
        policies=RolloutPolicies(default="main", versions={"main": 4, "helper": 0}, trained=frozenset({"main"})),
    )

    assert result.num_policy_excluded_datums > 0  # the helper's
    assert set(result.datum_trajectories or ()) == {root.trajectory_id}
    assert [datum_version(datum) for datum in result.datums] == [4, 4]  # main's version for the rollout
    assert result.own_versions == (4, 6)  # one per datum of main's, none of the helper's
    assert result.stamp_own_versions()
    assert [datum_version(datum) for datum in result.datums] == [4, 6]
    verdict = StaleFilter(1, {}, per_datum=True).check(None, result.datums, 6)
    assert not verdict.stale and verdict.masked == (0,)


def test_a_role_bound_to_an_unknown_runtime_fails_its_first_call_not_another_policy(served):
    gateway, main_policy, _ = served
    gateway.role_policies["stray"] = "missing"
    root = gateway.open_agent(rollout_id="r", trajectory_id="root", interactions={})
    stray = gateway.open_subagent(root, role="stray")

    with pytest.raises(KeyError):
        chat(gateway, stray, "hello")
    assert main_policy.calls == []


@pytest.mark.asyncio
async def test_code_the_policy_runs_mints_no_judge_agent_to_sample_the_frozen_judge(judged):
    """Red team: a harness in a task sandbox, whose agent key code the policy runs can read (``policy_only``), may make
    no judge call, so it mints no judge agent either, whose policy calls would sample the frozen judge in a subtree
    that never trains.  ``POST /v1/platoon/agents {"role": "judge"}`` gets the permission error (403), from its agent
    and from every agent minted under it, and nothing is minted, counted or sampled.  A harness on the rollout host
    still mints its judge, which samples the judge's policy."""

    gateway, main_policy, judge_policy = judged
    server = GatewayServer(gateway)
    await server.start(host="127.0.0.1")
    try:
        url = f"{server.base_url}/v1/platoon/agents"
        sandboxed = gateway.open_agent(rollout_id="sandboxed", trajectory_id="root", interactions={})
        sandboxed.policy_only = True  # as harness_rollout sets it for a harness in the task sandbox
        refusals = [await post(url, {"role": JUDGE_ROLE}, sandboxed.api_key)]
        _, helper = await post(url, {"role": "helper"}, sandboxed.api_key)
        refusals.append(await post(url, {"role": JUDGE_ROLE}, helper["api_key"]))  # the helper inherits policy_only
        host = gateway.open_agent(rollout_id="host", trajectory_id="root", interactions={})
        status, minted = await post(url, {"role": JUDGE_ROLE}, host.api_key)
        async with openai.AsyncOpenAI(base_url=minted["base_url"], api_key=minted["api_key"], max_retries=0) as client:
            verdict = await client.chat.completions.create(
                model="policy", messages=[{"role": "user", "content": "Grade it."}]
            )
    finally:
        await server.stop()

    for refused, body in refusals:
        assert (refused, body["error"]["type"]) == (403, "permission_error")
        assert "may not mint a judge agent" in body["error"]["message"]
    assert [agent.role for agent in gateway.agents("sandboxed")] == ["policy", "helper"]
    assert gateway._minted["sandboxed"] == 1  # the helper alone counts against the rollout's limit
    assert status == 201 and gateway.authenticate(minted["api_key"]).policy == "judge"
    assert (verdict.model, verdict.choices[0].message.content) == ("judge-model", "PASS")
    assert len(judge_policy.calls) == 1 and main_policy.calls == []  # the host's judge alone sampled the judge


def test_trusted_code_still_opens_a_judge_under_a_sandboxed_root(judged):
    """A program's judge (``EpisodeContext.judge_endpoint``) is opened by trusted code, not minted over HTTP, so a root
    whose harness runs in the task sandbox does not limit it: it samples the frozen judge and makes judge calls."""

    gateway, main_policy, judge_policy = judged
    root = gateway.open_agent(rollout_id="r", trajectory_id="root", interactions={})
    root.policy_only = True
    judge = gateway.open_subagent(root, role=JUDGE_ROLE, goal="judge")  # as EpisodeContext.judge_endpoint opens it

    request = ChatRequest.from_params([{"role": "user", "content": "Grade it."}], {})
    reply = asyncio.run(gateway.chat(judge, request, kind="judge"))

    assert (judge.policy, judge.policy_only, reply.model) == ("judge", False, "judge-model")
    assert len(judge_policy.calls) == 1 and main_policy.calls == []
