"""``credit: maxrl``, Maximum Likelihood RL advantages (Tajwar et al., arXiv:2602.02710).

Each member's rows are centered on its completed-root baseline (the group mean, or the leave-one-out mean with
``leave_one_out`` / ``leave_one_out_baseline``), then scaled by ``1 / max(mean, min_mean)`` whenever the group's
completed-root mean reward ``mean`` is positive:

    A_j = (r_j - b_j) / max(mean, min_mean)

For binary 0/1 rewards with group pass rate ``p = K / N``, a success gets ``(1 - p) / p`` and a failure gets ``-1``
(with standard group mean baseline), upweighting rare successes on harder tasks toward maximum-likelihood estimation
of log pass probability. Groups whose completed-root mean is ``<= 0`` keep scale ``1.0`` (and all-equal groups still
have zero advantages). ``min_mean`` (default ``0.05``) floors the denominator so tiny partial rewards cannot blow up
the scale.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

from platoon.train.credit.group import group_baselines

if TYPE_CHECKING:
    from platoon.train.credit.api import CreditCheckContext, CreditGroup, CreditSetup


@dataclass(frozen=True)
class MaxRLOptions:
    """Options for ``credit: maxrl`` (``environments[].credit_options``)."""

    # Floor on the group's positive mean reward denominator, preventing huge scales on tiny partial rewards.
    min_mean: float = 0.05
    # Whether to use leave-one-out baselines instead of the group mean (None: follow the entry's
    # ``leave_one_out_baseline`` workflow setting).
    leave_one_out: bool | None = None

    def __post_init__(self) -> None:
        if (
            isinstance(self.min_mean, bool)
            or not isinstance(self.min_mean, (int, float))
            or not math.isfinite(self.min_mean)
            or self.min_mean <= 0
        ):
            raise ValueError(f"maxrl min_mean must be a positive finite number, got {self.min_mean!r}")
        if self.leave_one_out is not None and not isinstance(self.leave_one_out, bool):
            raise ValueError(f"maxrl leave_one_out must be a boolean or null, got {self.leave_one_out!r}")


def maxrl_scale(completed_rewards: list[float], *, min_mean: float = 0.05) -> float:
    """Return ``1 / max(mean, min_mean)`` when the completed-root mean reward is positive, else ``1.0``."""

    if not completed_rewards:
        return 1.0
    mean = sum(completed_rewards) / len(completed_rewards)
    return 1.0 / max(mean, min_mean) if mean > 0 else 1.0


class MaxRL:
    """``credit: maxrl``: group-mean (or LOO) centered advantages scaled by ``1 / max(group_mean, min_mean)``."""

    needs_agents = False
    options_schema = MaxRLOptions

    def __init__(self, setup: "CreditSetup", options: MaxRLOptions | None = None) -> None:
        self.setup = setup
        self.options = options or MaxRLOptions()

    @staticmethod
    def check(options: MaxRLOptions, context: "CreditCheckContext") -> None:
        del options, context

    async def assign(self, group: "CreditGroup") -> None:
        members = group.members
        leave_one_out = (
            group.settings.leave_one_out_baseline
            if self.options.leave_one_out is None
            else self.options.leave_one_out
        )
        baselines = group_baselines(
            [member.task_reward for member in members],
            [member.task_reward_valid for member in members],
            leave_one_out=leave_one_out,
        )
        completed_rewards = [member.task_reward for member in members if member.task_reward_valid]
        scale = maxrl_scale(completed_rewards, min_mean=float(self.options.min_mean))
        for member, baseline in zip(members, baselines, strict=True):
            for sample in member.samples:
                sample.set_advantages((sample.advantages - baseline) * scale)
        completed = [
            (member.task_reward, baseline)
            for member, baseline in zip(members, baselines, strict=True)
            if member.task_reward_valid
        ]
        if completed:
            group.stats.scalar(
                **{
                    "credit/baseline/avg": sum(baseline for _, baseline in completed) / len(completed),
                    "credit/baseline/spread": max(b for _, b in completed) - min(b for _, b in completed),
                    "credit/root_advantage/abs_avg": (
                        sum(abs(reward - baseline) for reward, baseline in completed) / len(completed) * scale
                    ),
                    "credit/maxrl/scale_avg": scale,
                }
            )
