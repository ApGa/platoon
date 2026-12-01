"""Data processing utilities for tinker RL training.

This module provides functions to convert agent trajectories to tinker.Datum format
for training, including sequence merging for efficiency.

Sequence accumulation implementation is inspired by tinker_cookbook.rl.data_processing.trajectory_to_data:
https://raw.githubusercontent.com/thinking-machines-lab/tinker-cookbook/refs/heads/main/tinker_cookbook/rl/data_processing.py
"""

import logging
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Callable

import tinker
import torch
from tinker import TensorData

from platoon.gateway.core import TinkerLLMInteraction
from platoon.train.credit.api import Span
from platoon.utils.generation import MODEL_GENERATIONS_KEY
from platoon.utils.subagent_sampling import SubagentDatumSampler
from platoon.utils.trajectory_error_filtering import (
    ERROR_ACTION_MASK_KEY,
    completion_id_for_step,
    detected_error_completion_ids,
    detected_message_completion_ids,
)
from platoon.utils.trajectory_status import (
    EXCLUDE_FROM_POLICY_TRAINING_MISC_KEY,
    EXCLUDE_FROM_TRAINING_MISC_KEY,
    SUBAGENT_REWARD_VERIFIER_TASK_MISC_KEY,
    trajectory_lacks_verdict,
    trajectory_was_interrupted,
)

logger = logging.getLogger(__name__)

# loss_fn_inputs key carrying the server's routing handle (rollout routing replay, R3).
ROUTING_HANDLE_KEY = "routing_handle"


def _interaction_routing_id(interaction: TinkerLLMInteraction) -> int | None:
    """Return the sampled sequence's gateway routing id, if the proxy captured one."""

    routing_id = getattr(interaction, "routing_id", None)
    if routing_id is None or isinstance(routing_id, bool):
        return None
    return int(routing_id)


def _exclude_from_training(trajectory: dict) -> bool:
    misc = trajectory.get("misc", {})
    if isinstance(misc, dict) and bool(misc.get(EXCLUDE_FROM_TRAINING_MISC_KEY)):
        return True
    task = trajectory.get("task")
    task_misc = task.get("misc", {}) if isinstance(task, dict) else {}
    return isinstance(task_misc, dict) and bool(task_misc.get(SUBAGENT_REWARD_VERIFIER_TASK_MISC_KEY))


def _step_excluded_from_training(step: dict) -> bool:
    """A step annotated ``exclude_from_training`` (``ctx.annotate_step``): it stays in the trajectory for viewers,
    but its call contributes no tokens to any datum, e.g. a rejected condensation summary."""

    misc = step.get("misc") if isinstance(step, dict) else None
    return isinstance(misc, dict) and bool(misc.get(EXCLUDE_FROM_TRAINING_MISC_KEY))


def _exclude_from_policy_training(trajectory: dict) -> bool:
    """Return whether policy datums should be dropped while retaining stats."""

    misc = trajectory.get("misc", {})
    return isinstance(misc, dict) and bool(misc.get(EXCLUDE_FROM_POLICY_TRAINING_MISC_KEY))


def create_rightshifted_model_input_and_leftshifted_targets(
    chunks: list[tinker.ModelInputChunk],
) -> tuple[tinker.ModelInput, list[int]]:
    """
    Given a full sequence of model input chunks, create
     "inputs" (with last token removed); these are also list[ModelInputChunk] because text+images
     "targets" (with first token removed); these are list[int] text tokens

     Taken from https://github.com/thinking-machines-lab/tinker-cookbook/blob/main/tinker_cookbook/supervised/common.py
    """
    assert len(chunks) >= 1, "must have at least one chunk"

    last_chunk = chunks[-1]
    if not isinstance(last_chunk, tinker.types.EncodedTextChunk):
        raise ValueError("The last chunk must be a text chunk. Images are 0-loss anyways, so remove them beforehand.")

    total_length = sum(c.length for c in chunks)
    if total_length < 2:
        raise ValueError("need at least 2 tokens for input/target split")

    # Build input chunks: all but last, then append truncated last chunk
    input_chunks: list[tinker.ModelInputChunk] = list(chunks[:-1])
    if last_chunk.length > 1:
        input_chunks.append(tinker.types.EncodedTextChunk(tokens=last_chunk.tokens[:-1]))

    # Build target tokens: collect all tokens, then slice off first
    all_tokens: list[int] = []
    for chunk in chunks:
        if isinstance(chunk, tinker.types.EncodedTextChunk):
            all_tokens.extend(chunk.tokens)
        else:
            all_tokens.extend([0] * chunk.length)
    target_tokens = all_tokens[1:]

    return tinker.ModelInput(chunks=input_chunks), target_tokens


@dataclass
class TrajectoryStats:
    """Statistics for a single trajectory."""

    trajectory_id: str
    reward: float
    num_steps: int
    num_input_tokens: int
    num_output_tokens: int
    num_datums: int
    rewards_dict: dict[str, float] = field(default_factory=dict)
    is_root: bool = False
    # Tool-call blocks in the trajectory's model calls, from their generation records: parsed, parsed only by a
    # lenient rule (a missing close tag, say), and not parsed (left in the content).
    num_tool_calls: int = 0
    num_recovered_tool_calls: int = 0
    num_unparsed_tool_calls: int = 0


_SAMPLING_COUNT_FIELDS = (
    "eligible_datums",
    "retained_datums",
    "eligible_attention_tokens",
    "retained_attention_tokens",
    "eligible_loss_tokens",
    "retained_loss_tokens",
)


@dataclass
class DatumSamplingCounts:
    """Post-merge datum and token counts for one depth level."""

    eligible_datums: int = 0
    retained_datums: int = 0
    eligible_attention_tokens: int = 0
    retained_attention_tokens: int = 0
    eligible_loss_tokens: int = 0
    retained_loss_tokens: int = 0

    def merge(self, other: "DatumSamplingCounts") -> None:
        for field_name in _SAMPLING_COUNT_FIELDS:
            setattr(self, field_name, getattr(self, field_name) + getattr(other, field_name))


@dataclass
class SubagentDatumSamplingStats:
    """Sampling counters retained with a Tinker rollout collection result."""

    by_depth: dict[int, DatumSamplingCounts] = field(default_factory=dict)

    def record(self, datum: tinker.Datum, *, depth: int, retained: bool) -> None:
        counts = self.by_depth.setdefault(depth, DatumSamplingCounts())
        attention_tokens = int(datum.model_input.length)
        loss_tokens = int(datum.loss_fn_inputs["mask"].to_torch().sum().item())
        counts.eligible_datums += 1
        counts.eligible_attention_tokens += attention_tokens
        counts.eligible_loss_tokens += loss_tokens
        if retained:
            counts.retained_datums += 1
            counts.retained_attention_tokens += attention_tokens
            counts.retained_loss_tokens += loss_tokens

    def merge(self, other: "SubagentDatumSamplingStats") -> None:
        for depth, other_counts in other.by_depth.items():
            self.by_depth.setdefault(depth, DatumSamplingCounts()).merge(other_counts)

    def to_metrics(self) -> dict[str, float]:
        """Render backend-aligned overall and per-depth sampling metrics."""

        total = DatumSamplingCounts()
        metrics: dict[str, float] = {}
        for depth, counts in sorted(self.by_depth.items()):
            total.merge(counts)
            prefix = f"subagent_sampling/depth_{depth}"
            for field_name in _SAMPLING_COUNT_FIELDS:
                metrics[f"{prefix}/{field_name}"] = float(getattr(counts, field_name))
        for field_name in _SAMPLING_COUNT_FIELDS:
            metrics[f"subagent_sampling/{field_name}"] = float(getattr(total, field_name))
        return metrics


# The trajectory misc key under which the gateway records the agent that ran a trajectory: its ``agent_id``, its
# ``role`` and, in a run that samples several policies, its ``policy`` (platoon.gateway.trace.AGENT_MISC_KEY), and the
# role of a trajectory that records none.
AGENT_MISC_KEY = "agent"
DEFAULT_ROLE = "policy"
# The trajectory misc key under which a program names the spans of its agent's trajectory (platoon.train.credit.api
# .Span): a list of ``{"calls": [call id, ...], "reward": finite number or None}``, each call by its step's completion
# id.
SPANS_MISC_KEY = "spans"


@dataclass(frozen=True)
class AgentTag:
    """Who produced one trajectory of a rollout, for a credit estimator that reads agents (``tag_datums``): the agent
    the gateway recorded (a trajectory that records none, which a rollout run outside the gateway writes, is its own
    agent, of the root's default role), its parent's trajectory (None for the root), its depth in the tree, its
    processed reward, None when it is no score: the trajectory was interrupted, or it is a child whose verifier gave
    no verdict; its rows then train nothing; and the spans its trajectory names."""

    trajectory_id: str
    agent_id: str
    role: str
    parent_id: str | None
    depth: int
    reward: float | None
    # The policy the agent sampled, in a rollout of several policies (``policies``); None in a run of one.
    policy: str | None = None
    # The spans its trajectory names (SPANS_MISC_KEY), each once; None when it names none (and in a tag pickled before
    # the field, by this class default).
    spans: tuple[Span, ...] | None = None


@dataclass(frozen=True)
class RolloutPolicies:
    """The policies of a rollout that sampled several (worker protocol 3): the agents' default policy (``default``),
    which a trajectory that records no policy sampled; the version of each, that of the oldest sample of it the rollout
    used, which its trajectories' datums are stamped with; and the policies training trains (``trained``): only their
    trajectories make datums, while a frozen policy's agents keep their rewards and tags."""

    default: str
    versions: Mapping[str, int]
    trained: frozenset[str]

    def of(self, trajectory: dict) -> str:
        """The policy that sampled ``trajectory``, as the gateway recorded it in its misc; the default without one."""

        misc = trajectory.get("misc")
        agent = misc.get(AGENT_MISC_KEY) if isinstance(misc, dict) else None
        policy = agent.get("policy") if isinstance(agent, dict) else None
        return str(policy) if policy else self.default


@dataclass
class TrajectoryCollectionResult:
    """Result from processing a trajectory collection."""

    datums: list[tinker.Datum]
    task_reward: float  # Reward of the root trajectory
    trajectory_stats: list[TrajectoryStats]
    root_rewards_dict: dict[str, float]  # Reward components from root trajectory
    subagent_sampling_stats: SubagentDatumSamplingStats = field(default_factory=SubagentDatumSamplingStats)
    num_policy_excluded_datums: int = 0
    # Interrupted roots may carry a partial reward which is useful for metrics,
    # but must not participate in group advantage centering.
    task_reward_valid: bool = True
    # With ``tag_datums``, or when a trajectory names spans: every trajectory's agent, and each datum's trajectory,
    # aligned with ``datums`` as converted.  None otherwise.
    agents: tuple[AgentTag, ...] | None = None
    datum_trajectories: tuple[str, ...] | None = None
    # Each datum's own policy version, in the order of ``datums`` as the conversion returned them: the oldest version
    # its merged calls sampled, or the one it carries (its ``checkpoint_version``: its rollout's, or in a rollout of
    # several policies its own policy's) when a call recorded none.  Empty from a conversion that gives none (and in a
    # result pickled before the field, by this class default).  Whatever changes ``datums`` afterwards, such as the
    # group's error-token filter, leaves it as it was: stamp first.
    own_versions: tuple[int, ...] = ()
    # Each datum's model calls, in the order of ``datums`` as the conversion returned them: each call whose sampled
    # tokens the datum trains, with its id (its step's ``completion_id``) and the target tokens ``[start, end)`` they
    # fill, in the order the datum merged them (``TrainingSample.calls``).  Empty from a conversion that gives none, as
    # ``own_versions`` is.  The group's error-token filter, which runs once credit is assigned, may mask a call's
    # tokens after it: the mask stays the authority.
    datum_calls: tuple[tuple[tuple[str, int, int], ...], ...] = ()

    def stamp_own_versions(self) -> bool:
        """Stamp each datum with its own policy version (``own_versions``) in place of the one it carries, as the
        per-datum stale filter judges it (``train.stale_filter: datum``).  Whether it did: a result whose
        ``own_versions`` do not match its ``datums`` in number (none given, or datums dropped or added since the
        conversion) keeps the ones they carry."""

        if len(self.own_versions) != len(self.datums):
            return False
        for datum, version in zip(self.datums, self.own_versions, strict=True):
            datum.loss_fn_inputs["checkpoint_version"] = TensorData.from_torch(torch.tensor([version]))
        return True


FlatObElem = int | tinker.ModelInputChunk
FlatOb = list[FlatObElem]


def _flatten_chunks(chunks: list[tinker.ModelInputChunk]) -> FlatOb:
    """Flatten ModelInput chunks into a list of ints and special chunks."""
    out: FlatOb = []
    for chunk in chunks:
        if isinstance(chunk, tinker.EncodedTextChunk):
            out.extend(chunk.tokens)
        else:
            out.append(chunk)
    return out


def _flat_ob_token_len(flat_ob: FlatOb) -> int:
    """Get the token length of a flattened observation."""
    out = 0
    for elem in flat_ob:
        if isinstance(elem, int):
            out += 1
        else:
            out += elem.length
    return out


def _is_prefix(seq1: FlatOb, seq2: FlatOb) -> bool:
    """Check if seq1 is a prefix of seq2."""
    return len(seq1) <= len(seq2) and seq2[: len(seq1)] == seq1


def _flat_ob_to_model_input(flat_ob: FlatOb) -> tinker.ModelInput:
    """Convert a flattened observation back to a ModelInput."""
    out: list[tinker.ModelInputChunk] = []
    current_text_chunk: list[int] = []

    def flush_text_chunk():
        if current_text_chunk:
            out.append(tinker.EncodedTextChunk(tokens=list(current_text_chunk)))
            current_text_chunk.clear()

    for elem in flat_ob:
        if isinstance(elem, int):
            current_text_chunk.append(elem)
        else:
            flush_text_chunk()
            out.append(elem)
    flush_text_chunk()
    return tinker.ModelInput(chunks=out)


@dataclass
class SequenceAccumulator:
    """Accumulates tokens across steps to enable sequence merging."""

    full_sequence: FlatOb = field(default_factory=list)
    sampled_logprobs: list[float] = field(default_factory=list)
    advantages: list[float] = field(default_factory=list)
    mask: list[float] = field(default_factory=list)
    error_action_mask: list[bool] | None = None
    # Gateway routing id (rollout routing replay) of the LAST interaction merged
    # into this sequence. Because merged interactions are prefix extensions, the
    # accumulated tokens equal that call's prompt + generated tokens, so its
    # captured expert routing covers the whole datum.
    last_routing_id: int | None = None
    # The policy version each merged interaction sampled (None: it recorded none).
    versions: list[int | None] = field(default_factory=list)
    # Each merged interaction whose sampled tokens train: its call id and the datum's target tokens ``[start, end)``
    # those tokens fill.
    calls: list[tuple[str, int, int]] = field(default_factory=list)

    def clear(self):
        self.full_sequence = []
        self.sampled_logprobs = []
        self.advantages = []
        self.mask = []
        if self.error_action_mask is not None:
            self.error_action_mask = []
        self.last_routing_id = None
        self.versions = []
        self.calls = []

    def own_version(self, rollout_version: int) -> int:
        """The policy version of the datum this sequence makes: the oldest its merged calls sampled, or
        ``rollout_version`` when one of them recorded none."""

        known = [version for version in self.versions if version is not None]
        return min(known) if known and len(known) == len(self.versions) else rollout_version


def make_datum_from_accumulator(
    accumulator: SequenceAccumulator,
    checkpoint_version: int,
    traj_depth: int | None = None,
    traj_start: bool = False,
) -> tinker.Datum:
    """Create a tinker.Datum from the accumulated sequence data.

    Following the format from tinker_cookbook.rl.data_processing.trajectory_to_data.
    """
    all_tokens_T = _flat_ob_to_model_input(accumulator.full_sequence)
    input_tokens_T, target_tokens_T = create_rightshifted_model_input_and_leftshifted_targets(list(all_tokens_T.chunks))
    sampled_logprobs_T = accumulator.sampled_logprobs[1:]
    advantages_T = accumulator.advantages[1:]
    mask_T = accumulator.mask[1:]

    assert (
        input_tokens_T.length == len(target_tokens_T) == len(sampled_logprobs_T) == len(advantages_T) == len(mask_T)
    ), (
        f"Length mismatch: input={input_tokens_T.length} target={len(target_tokens_T)} logprobs={len(sampled_logprobs_T)}"  # noqa: E501
    )

    loss_fn_inputs = {
        "target_tokens": TensorData.from_torch(torch.tensor(target_tokens_T)),
        "logprobs": TensorData.from_torch(torch.tensor(sampled_logprobs_T)),
        "advantages": TensorData.from_torch(torch.tensor(advantages_T)),
        "mask": TensorData.from_torch(torch.tensor(mask_T)),
        # Store checkpoint_version for staleness checking (will be stripped before forward_backward)
        "checkpoint_version": TensorData.from_torch(torch.tensor([checkpoint_version])),
    }
    if accumulator.error_action_mask is not None:
        if len(accumulator.error_action_mask) != len(accumulator.full_sequence):
            raise ValueError(
                "error-action mask/token alignment mismatch: "
                f"tokens={len(accumulator.full_sequence)}, mask={len(accumulator.error_action_mask)}"
            )
        # Store as int64 (0/1) rather than bool: tinker>=0.40 TensorData only supports int64/float32,
        # and filter_error_tokens converts it back with .bool().
        loss_fn_inputs[ERROR_ACTION_MASK_KEY] = TensorData.from_torch(
            torch.tensor(accumulator.error_action_mask[1:], dtype=torch.int64)
        )
    if traj_depth is not None:
        loss_fn_inputs["traj_depth"] = TensorData.from_torch(torch.tensor([traj_depth], dtype=torch.long))
        loss_fn_inputs["traj_start"] = TensorData.from_torch(torch.tensor([1.0 if traj_start else 0.0]))
    if accumulator.last_routing_id is not None:
        # R3: int64 [1] handle of the last merged sample call. A server with
        # rollout routing replay materializes the sampled expert routing for
        # the datum from it; never stripped by the trainer.
        loss_fn_inputs[ROUTING_HANDLE_KEY] = TensorData.from_torch(
            torch.tensor([int(accumulator.last_routing_id)], dtype=torch.int64)
        )

    return tinker.Datum(
        model_input=input_tokens_T,
        loss_fn_inputs=loss_fn_inputs,
    )


@dataclass
class TrajectoryDataResult:
    """Result from processing a single trajectory."""

    datums: list[tinker.Datum]
    num_steps: int  # Number of valid steps found
    num_input_tokens: int
    num_output_tokens: int
    # Each datum's own policy version (SequenceAccumulator.own_version), in the order of ``datums``.
    own_versions: list[int] = field(default_factory=list)
    # Each datum's model calls (SequenceAccumulator.calls), in the order of ``datums``.
    datum_calls: list[tuple[tuple[str, int, int], ...]] = field(default_factory=list)


def tool_call_counts(trajectory: dict) -> dict[str, int]:
    """The ``num_*tool_calls`` fields of :class:`TrajectoryStats` from the trajectory's per-call generation records
    (``MODEL_GENERATIONS_KEY``): the parsed, recovered and unparsed tool-call blocks of its model calls."""

    misc = trajectory.get("misc") if isinstance(trajectory, dict) else None
    generations = misc.get(MODEL_GENERATIONS_KEY) if isinstance(misc, dict) else None
    counts = {"num_tool_calls": 0, "num_recovered_tool_calls": 0, "num_unparsed_tool_calls": 0}
    for record in (generations or {}).values() if isinstance(generations, dict) else ():
        if isinstance(record, dict):
            counts["num_tool_calls"] += int(record.get("parsed_tool_calls") or 0)
            counts["num_recovered_tool_calls"] += int(record.get("recovered_tool_calls") or 0)
            counts["num_unparsed_tool_calls"] += int(record.get("unparsed_tool_calls") or 0)
    return counts


def trajectory_to_data(
    trajectory: dict,
    interactions: dict[str, TinkerLLMInteraction],
    task_id: str,
    trajectory_id: str,
    trajectory_advantage: float,
    checkpoint_version: int,
    filter_errors: bool = False,
    trajectory_reward: float = 0.0,
    traj_depth: int | None = None,
    filter_message_actions: bool = False,
    extra_error_completion_ids: Iterable[str] = (),
) -> TrajectoryDataResult:
    """Convert a trajectory to training data, merging sequences when possible.

    If observations are prefixes of subsequent observations (i.e., the sequence
    grows by appending), we can merge them into a single Datum for efficiency.

    Args:
        trajectory: Trajectory dictionary containing steps.
        interactions: Dict mapping completion_id to TinkerLLMInteraction.
        task_id: Task identifier for logging.
        trajectory_id: Trajectory identifier for logging.
        trajectory_advantage: The advantage for this trajectory (reward - mean_reward).
        checkpoint_version: The checkpoint version every datum carries for staleness checking (its rollout's, or in a
            rollout of several policies its trajectory's policy's); each datum's own, the oldest its merged calls
            sampled, is in the result's ``own_versions``.
        filter_errors: Whether to mark erroneous completion tokens for deferred filtering.
        filter_message_actions: Exclude agent-message tokens from policy loss while retaining context.
        extra_error_completion_ids: Additional completion IDs (e.g. from ``web_guard``) to mark for deferred
            error filtering.
        trajectory_reward: Retained for call-site compatibility. Error
            filtering is deferred until centered advantages are available.

    Returns:
        TrajectoryDataResult with datums and statistics.
    """
    data: list[tinker.Datum] = []
    own_versions: list[int] = []  # each datum's own policy version
    datum_calls: list[tuple[tuple[str, int, int], ...]] = []  # each datum's model calls
    extra_errors = set(extra_error_completion_ids)
    use_error_mask = filter_errors or bool(extra_errors)
    accumulator = SequenceAccumulator(error_action_mask=[] if use_error_mask else None)
    count_found = 0
    total_input_tokens = 0
    total_output_tokens = 0
    seen_completion_ids: set[str] = set()
    deferred_error_completion_ids = (
        detected_error_completion_ids(trajectory.get("steps", ())) if filter_errors else set()
    ) | extra_errors
    message_completion_ids = (
        detected_message_completion_ids(trajectory.get("steps", ())) if filter_message_actions else set()
    )

    for i, step in enumerate(trajectory["steps"]):
        # Check if we should skip this step
        if _step_excluded_from_training(step):
            continue
        completion_id = completion_id_for_step(step)
        if completion_id is None:
            continue

        if completion_id in seen_completion_ids:
            continue

        if completion_id not in interactions:
            logger.warning(f"Completion ID {completion_id} not found in interactions for task {task_id}")
            continue

        interaction = interactions[completion_id]
        # OpenHands can serialize one parallel LLM response over several
        # environment steps. Its sampled tokens belong in the batch once.
        seen_completion_ids.add(completion_id)
        count_found += 1

        # Get observation and action
        ob = interaction.obs
        ob_flat = _flatten_chunks(list(ob.chunks))
        ac_tokens = list(interaction.action.tokens)
        ac_logprobs = list(interaction.action.logprobs)

        # Track token counts per step (before merging)
        step_input_tokens = _flat_ob_token_len(ob_flat)
        step_output_tokens = len(ac_tokens)
        total_input_tokens += step_input_tokens
        total_output_tokens += step_output_tokens

        # Determine if we can extend the current sequence or need to start fresh
        if len(accumulator.full_sequence) == 0:
            delta_ob_flat = ob_flat
        elif _is_prefix(accumulator.full_sequence, ob_flat):
            # Observation extends the current sequence - we can merge
            delta_ob_flat = ob_flat[len(accumulator.full_sequence) :]
        else:
            # New sequence doesn't extend current - flush and start new
            data.append(
                make_datum_from_accumulator(
                    accumulator,
                    checkpoint_version,
                    traj_depth=traj_depth,
                    traj_start=len(data) == 0,
                )
            )
            own_versions.append(accumulator.own_version(checkpoint_version))
            datum_calls.append(tuple(accumulator.calls))
            accumulator.clear()
            delta_ob_flat = ob_flat

        # Add observation tokens (with 0.0 logprobs and 0.0 mask - don't train on prompts)
        delta_ob_len = _flat_ob_token_len(delta_ob_flat)
        accumulator.full_sequence.extend(delta_ob_flat)
        accumulator.sampled_logprobs.extend([0.0] * delta_ob_len)
        accumulator.advantages.extend([0.0] * delta_ob_len)
        accumulator.mask.extend([0.0] * delta_ob_len)
        if accumulator.error_action_mask is not None:
            accumulator.error_action_mask.extend([False] * delta_ob_len)

        # Add action tokens (with actual logprobs and advantages). The datum's targets drop the sequence's first token,
        # so the call's sampled tokens fill its targets from one position before their place in the sequence.
        start = len(accumulator.advantages) - 1
        accumulator.full_sequence.extend(ac_tokens)
        accumulator.sampled_logprobs.extend(ac_logprobs)
        # Keep messages in the model's context and routing sequence, but give
        # them no gradient for either advantage sign. Masked positions stay
        # zero during group centering; Tinker ultimately receives advantages.
        trainable = completion_id not in message_completion_ids
        if trainable:
            accumulator.calls.append((completion_id, start, start + len(ac_tokens)))
        accumulator.advantages.extend([trajectory_advantage if trainable else 0.0] * len(ac_tokens))
        accumulator.mask.extend([float(trainable)] * len(ac_tokens))
        if accumulator.error_action_mask is not None:
            accumulator.error_action_mask.extend([completion_id in deferred_error_completion_ids] * len(ac_tokens))
        # The accumulated sequence now equals this interaction's prompt +
        # completion, so its routing capture (if any) covers the datum.
        accumulator.last_routing_id = _interaction_routing_id(interaction)
        accumulator.versions.append(getattr(interaction, "version", None))

    # Flush remaining accumulated data
    if accumulator.full_sequence:
        data.append(
            make_datum_from_accumulator(
                accumulator,
                checkpoint_version,
                traj_depth=traj_depth,
                traj_start=len(data) == 0,
            )
        )
        own_versions.append(accumulator.own_version(checkpoint_version))
        datum_calls.append(tuple(accumulator.calls))

    if filter_message_actions and traj_depth is not None:
        # Empty datums survive until group centering so completed message-only
        # rollouts still contribute their rewards to the baseline. Mark the
        # first trainable datum for depth weighting after those are removed.
        started = False
        for datum in data:
            trainable = bool(datum.loss_fn_inputs["mask"].to_torch().any())
            datum.loss_fn_inputs["traj_start"] = TensorData.from_torch(torch.tensor([float(trainable and not started)]))
            started = started or trainable

    logger.debug(
        f"Found {count_found} steps, produced {len(data)} datums for task {task_id} trajectory {trajectory_id}"
    )

    return TrajectoryDataResult(
        datums=data,
        num_steps=count_found,
        num_input_tokens=total_input_tokens,
        num_output_tokens=total_output_tokens,
        own_versions=own_versions,
        datum_calls=datum_calls,
    )


def get_train_data_for_trajectory_collection(
    trajectory_collection: dict,
    interactions: dict[str, TinkerLLMInteraction],
    task_id: str,
    checkpoint_version: int,
    filter_errors: bool = False,
    reward_processor: Callable[[dict], tuple[float, dict]] = lambda traj: (traj["reward"], {}),
    include_traj_depth: bool = False,
    include_traj_start: bool = False,
    subagent_datum_sampler: SubagentDatumSampler | None = None,
    filter_message_actions: bool = False,
    tag_datums: bool = False,
    policies: RolloutPolicies | None = None,
) -> TrajectoryCollectionResult:
    """Extract training data from all trajectories in a collection.

    A trajectory collection may contain multiple trajectories when using multi-agent
    rollouts. The first trajectory is the "root" trajectory, and others are subagent
    trajectories.

    Args:
        trajectory_collection: Dictionary with 'trajectories' key mapping to trajectory dicts.
        interactions: Dict mapping completion_id to TinkerLLMInteraction.
        task_id: Task identifier for logging.
        checkpoint_version: The rollout's checkpoint version, which every datum carries for staleness checking
            (under ``policies``, its own policy's instead); each datum's own is in the result's ``own_versions``.
        filter_errors: Whether to mark erroneous completion tokens for deferred filtering.
        filter_message_actions: Exclude agent-message tokens from policy loss while retaining context.
        reward_processor: Function to process trajectory rewards.
        subagent_datum_sampler: Optional deterministic sampler applied to each
            non-root trajectory after its steps have been merged into datums.
        tag_datums: Also give every trajectory's agent and each datum's
            trajectory (``agents``, ``datum_trajectories``), for a credit
            estimator that reads agents.  A collection whose trajectory names
            spans (``SPANS_MISC_KEY``) is tagged either way, so that the
            trainer sees spans that its credit would not read, and refuses
            them.
        policies: For a rollout that sampled several policies: each
            trajectory's datums are stamped with its own policy's version
            (instead of ``checkpoint_version``), and only the trajectories
            of the policies training trains make datums; the others count as
            excluded from the policy, as a failed child's do.

    Returns:
        TrajectoryCollectionResult with datums and per-trajectory statistics.
    """
    train_data: list[tinker.Datum] = []
    own_versions: list[int] = []
    datum_calls: list[tuple[tuple[str, int, int], ...]] = []
    trajectory_stats: list[TrajectoryStats] = []
    task_reward = 0.0
    root_rewards_dict: dict[str, float] = {}
    sampling_stats = SubagentDatumSamplingStats()
    num_policy_excluded_datums = 0
    trajectories = trajectory_collection["trajectories"]
    root_trajectory_id = next(iter(trajectories), None)
    task_reward_valid = True
    if root_trajectory_id is not None:
        task_reward_valid = not trajectory_was_interrupted(trajectories[root_trajectory_id])
    tag_datums = tag_datums or any(
        _names_spans(trajectory) for trajectory in trajectories.values() if not _exclude_from_training(trajectory)
    )
    need_depths = include_traj_depth or subagent_datum_sampler is not None or tag_datums
    agents: list[AgentTag] = []
    datum_trajectories: list[str] = []
    depth_map = _compute_trajectory_depths(trajectory_collection) if need_depths else {}

    # Process every trainable trajectory's reward before sampling any datums.
    # Recursive reward processors may depend on child outcomes attached to the
    # complete tree, and reward/stat records must not depend on which child
    # datums happen to survive the Bernoulli draw.
    from platoon.guards.web_guard import evaluate_web_guard
    from platoon.train.components import EnvironmentRoute

    processed_trajectories: list[tuple[str, dict, float, dict[str, float], bool, int, bool, frozenset[str]]] = []
    for trajectory_id, trajectory in trajectories.items():
        if _exclude_from_training(trajectory):
            continue
        trajectory_reward, rewards_dict = reward_processor(trajectory)
        guard_error_ids: frozenset[str] = frozenset()
        route = EnvironmentRoute.of_trajectory(trajectory)
        if route is not None and route.web_guard is not None:
            verdict = evaluate_web_guard(trajectory, route.web_guard, reward_before=trajectory_reward)
            if verdict is not None:
                rewards_dict = dict(rewards_dict)
                rewards_dict["web_guard/flagged"] = 1.0 if verdict.flagged else 0.0
                if verdict.zero_reward:
                    trajectory_reward = 0.0
                if verdict.mask_completions:
                    guard_error_ids = verdict.offending_completion_ids
        is_root = trajectory_id == root_trajectory_id
        depth = depth_map.get(trajectory_id, 0)
        # Roots are mandatory policy data. The source marker is child-only,
        # but keep that invariant explicit at the converter boundary.
        policy_ineligible = trajectory_was_interrupted(trajectory) or (
            not is_root and _exclude_from_policy_training(trajectory)
        )
        processed_trajectories.append(
            (
                trajectory_id,
                trajectory,
                trajectory_reward,
                rewards_dict,
                is_root,
                depth,
                policy_ineligible,
                guard_error_ids,
            )
        )

    if processed_trajectories:
        root_entry = next((entry for entry in processed_trajectories if entry[4]), processed_trajectories[0])
        task_reward = root_entry[2]
        root_rewards_dict = root_entry[3]

    for (
        trajectory_id,
        trajectory,
        trajectory_reward,
        rewards_dict,
        is_root,
        depth,
        policy_ineligible,
        guard_error_ids,
    ) in processed_trajectories:
        policy, version = None, checkpoint_version
        if policies is not None:
            policy = policies.of(trajectory)
            version = policies.versions[policy]  # its own policy's
            # A policy training does not train (a frozen judge's) makes no datums, whatever its agent's role.
            policy_ineligible = policy_ineligible or policy not in policies.trained
        # Advantage will be set later after all rollouts complete
        result = trajectory_to_data(
            trajectory=trajectory,
            interactions=interactions,
            task_id=task_id,
            trajectory_id=trajectory_id,
            trajectory_advantage=trajectory_reward,  # Will be further processed later.
            checkpoint_version=version,
            filter_errors=filter_errors,
            filter_message_actions=filter_message_actions,
            trajectory_reward=trajectory_reward,
            traj_depth=depth if include_traj_depth else None,
            extra_error_completion_ids=guard_error_ids,
        )

        if policy_ineligible:
            # Keep reward processing and full TrajectoryStats above/below, but
            # never train policy tokens from a child whose verifier failed or
            # did not finish. These datums are outside Bernoulli eligibility.
            keep_mask = [False] * len(result.datums)
            num_policy_excluded_datums += len(result.datums)
        elif subagent_datum_sampler is None:
            keep_mask = [True] * len(result.datums)
        else:
            keep_mask = subagent_datum_sampler.sample_mask(
                task_id=task_id,
                trajectory_id=trajectory_id,
                depth=depth,
                num_datums=len(result.datums),
            )
            if len(keep_mask) != len(result.datums):
                raise ValueError(
                    "subagent datum sampler returned a mask with the wrong length: "
                    f"trajectory={trajectory_id}, datums={len(result.datums)}, mask={len(keep_mask)}"
                )

        retained_datums: list[tinker.Datum] = []
        # Each datum's own version; a trajectory conversion that gives none leaves each its trajectory's (``version``:
        # its rollout's, or in a rollout of several policies its own policy's).
        versions = result.own_versions or [version] * len(result.datums)
        # Each datum's model calls; none for a trajectory conversion that gives none.
        calls_of = result.datum_calls or [()] * len(result.datums)
        for datum, own_version, calls, retained in zip(result.datums, versions, calls_of, keep_mask, strict=True):
            if subagent_datum_sampler is not None and not policy_ineligible:
                sampling_stats.record(datum, depth=depth, retained=retained)
            if retained:
                retained_datums.append(datum)
                own_versions.append(own_version)
                datum_calls.append(calls)

        # Sampling may remove the datum which originally carried traj_start.
        # Mark the first *retained* datum so depth weighting counts only
        # trajectories represented in the actual training batch.
        trajectory_started = False
        for datum in retained_datums:
            if include_traj_start:
                trainable = bool(datum.loss_fn_inputs["mask"].to_torch().any())
                datum.loss_fn_inputs["traj_start"] = TensorData.from_torch(
                    torch.tensor([float(trainable and not trajectory_started)])
                )
                trajectory_started = trajectory_started or trainable
            else:
                datum.loss_fn_inputs.pop("traj_start", None)

        train_data.extend(retained_datums)
        if tag_datums:
            agents.append(_agent_tag(trajectory_id, trajectory, depth, trajectory_reward, policy))
            datum_trajectories.extend([trajectory_id] * len(retained_datums))

        # Record per-trajectory stats
        trajectory_stats.append(
            TrajectoryStats(
                trajectory_id=trajectory_id,
                reward=trajectory_reward,
                num_steps=result.num_steps,
                num_input_tokens=result.num_input_tokens,
                num_output_tokens=result.num_output_tokens,
                # Keep trajectory stats sampling-independent. Dedicated
                # sampling metrics expose the retained datum count.
                num_datums=len(result.datums),
                rewards_dict=rewards_dict,
                is_root=is_root,
                **tool_call_counts(trajectory),
            )
        )

    if not train_data:
        logger.warning(f"No train data found for any trajectory for task {task_id}")

    return TrajectoryCollectionResult(
        datums=train_data,
        task_reward=task_reward,
        trajectory_stats=trajectory_stats,
        root_rewards_dict=root_rewards_dict,
        subagent_sampling_stats=sampling_stats,
        num_policy_excluded_datums=num_policy_excluded_datums,
        task_reward_valid=task_reward_valid,
        agents=tuple(agents) if tag_datums else None,
        datum_trajectories=tuple(datum_trajectories) if tag_datums else None,
        own_versions=tuple(own_versions),
        datum_calls=tuple(datum_calls),
    )


def _agent_tag(trajectory_id: str, trajectory: dict, depth: int, reward: float, policy: str | None = None) -> AgentTag:
    """The :class:`AgentTag` of one converted trajectory: its agent as the gateway recorded it in its misc, its parent
    (``parent_info``), its depth, its processed ``reward``, None when it was interrupted or its verifier gave no
    verdict, its ``policy`` (None in a run of one) and the spans it names (:func:`_spans`)."""

    misc = trajectory.get("misc")
    agent = misc.get(AGENT_MISC_KEY) if isinstance(misc, dict) else None
    agent = agent if isinstance(agent, dict) else {}
    parent = trajectory.get("parent_info")
    scored = not trajectory_was_interrupted(trajectory) and not trajectory_lacks_verdict(trajectory)
    return AgentTag(
        trajectory_id=trajectory_id,
        agent_id=str(agent.get("agent_id") or trajectory_id),
        role=str(agent.get("role") or DEFAULT_ROLE),
        parent_id=parent.get("id") if isinstance(parent, dict) else None,
        depth=depth,
        reward=float(reward) if scored else None,
        policy=policy,
        spans=_spans(trajectory_id, trajectory),
    )


def _names_spans(trajectory: dict) -> bool:
    misc = trajectory.get("misc")
    return isinstance(misc, dict) and SPANS_MISC_KEY in misc


def _spans(trajectory_id: str, trajectory: dict) -> tuple[Span, ...] | None:
    """The spans ``trajectory`` names (its ``misc["spans"]``), in its order; None when it names none.  A
    ``ValueError`` for spans of another shape than a list of ``{"calls": [call id, ...], "reward": finite number or
    None}``, for a call that no step of the trajectory made, and for a call that two spans name: a call lies in one
    span."""

    if not _names_spans(trajectory):
        return None
    named = trajectory["misc"][SPANS_MISC_KEY]
    where = f"trajectory {trajectory_id}'s misc[{SPANS_MISC_KEY!r}]"
    if not isinstance(named, list):
        raise ValueError(f"{where} is no list of spans: {named!r}")
    made = {completion_id_for_step(step) for step in trajectory.get("steps", ())}
    spans: list[Span] = []
    named_calls: set[str] = set()
    for index, span in enumerate(named):
        shape = f"{where}[{index}] is no {{'calls': [call id, ...], 'reward': finite number or None}}: {span!r}"
        if not isinstance(span, dict) or not isinstance(span.get("calls"), list) or "reward" not in span:
            raise ValueError(shape)
        calls, reward = span["calls"], span["reward"]
        bad_reward = isinstance(reward, bool) or not isinstance(reward, int | float | None)
        bad_reward = bad_reward or (reward is not None and not math.isfinite(reward))
        if bad_reward or not all(isinstance(call, str) for call in calls):
            raise ValueError(shape)
        if unknown := sorted(set(calls) - made):
            raise ValueError(f"{where}[{index}] names calls that no step of the trajectory made: {unknown}")
        if twice := sorted(named_calls.intersection(calls)):
            raise ValueError(
                f"{where}[{index}] names calls an earlier span names, and a call lies in one span: {twice}"
            )
        named_calls.update(calls)
        spans.append(Span(frozenset(calls), None if reward is None else float(reward)))
    return tuple(spans)


def _compute_trajectory_depths(trajectory_collection: dict) -> dict[str, int]:
    """Compute trajectory depth from parent links in the rollout tree."""
    trajectories = trajectory_collection.get("trajectories", {})
    if not trajectories:
        return {}

    traj_ids = list(trajectories.keys())
    root_id = traj_ids[0]
    parents: dict[str, str | None] = {}
    for traj_id, traj in trajectories.items():
        parent_info = traj.get("parent_info")
        parents[traj_id] = parent_info.get("id") if isinstance(parent_info, dict) else None

    depth_cache: dict[str, int] = {}

    def _depth_for(traj_id: str) -> int:
        if traj_id in depth_cache:
            return depth_cache[traj_id]
        parent_id = parents.get(traj_id)
        if traj_id == root_id or parent_id is None or parent_id not in parents:
            depth_cache[traj_id] = 0
            return 0
        depth_cache[traj_id] = _depth_for(parent_id) + 1
        return depth_cache[traj_id]

    return {traj_id: _depth_for(traj_id) for traj_id in traj_ids}
