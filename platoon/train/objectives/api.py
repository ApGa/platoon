"""What a policy's rows train under (:class:`Objective`).  Imports no Tinker.

A learner (:mod:`platoon.train.policy.learner`) sends each microbatch to ``forward_backward`` under the objective's
loss, and records the objective's metrics of each; the step that prepares the microbatch leaves out of the datums it
sends the loss inputs that only the trainer reads (``side_channels``), and keeps the originals for the metrics.  One of
those inputs is the action tokens a datum represents (``LOSS_NORMALIZATION_TOKENS_KEY``), which the batch transforms
(:mod:`platoon.train.step.batch_transforms`) set and read under the name defined here.  Whether a loss's objective is
zero for zero advantages (:func:`objective_is_zero_for_zero_advantages`) is read by a step's zero-advantage filter and
by the group admission rules' check of the run's loss.
"""

from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    import tinker

# The loss input in which a datum carries the action tokens it represents, Tinker's original loss denominator, once the
# zero-advantage filter removed zero-gradient datums from model compute; read by the trainer only.
LOSS_NORMALIZATION_TOKENS_KEY = "_loss_normalization_tokens"


_SCORE_CENTERING_CONFIG_KEYS = frozenset(
    {
        "score_centering_is",
        "is_mode",
        "tis_clip",
        "score_centering_tis_clip",
        "mis_low",
        "score_centering_mis_low",
        "mis_high",
        "score_centering_mis_high",
        "alpha",
        "score_centering_alpha",
    }
)


def objective_is_zero_for_zero_advantages(loss_fn: str, loss_fn_config: dict | None) -> bool:
    """Whether zero advantages guarantee a zero objective for a known RL loss.

    Unknown options may add an advantage-independent KL/entropy/other term.
    Be conservative until their semantics are explicitly supported here.
    """

    config = loss_fn_config or {}
    if loss_fn in {"cispo", "ppo", "importance_sampling"}:
        return not (set(config) - {"clip_low_threshold", "clip_high_threshold"})
    if loss_fn == "score_centering":
        return not (set(config) - _SCORE_CENTERING_CONFIG_KEYS)
    return False


def objective_requires_ephemeral_sampler_state(loss_fn: str) -> bool:
    """Whether ``loss_fn`` requires ephemeral gateway-side sampler state that cannot survive a gateway restart.

    ``score_centering`` depends on the gateway's in-memory top-K candidate cache populated during sampling. Kept
    groups serialized to disk omit those top-K payloads, so resuming them against a fresh gateway fails coverage
    checks and they must be rolled out again instead.
    """

    return loss_fn == "score_centering"


class Objective(Protocol):
    """What a policy's rows train under: one of the Tinker service's built-in losses (``loss_fn``, such as ``cispo``)
    with its keyword arguments, the loss inputs the datums carry for the trainer only, and the training metrics of
    each microbatch."""

    loss_fn: str
    loss_fn_config: dict[str, Any]
    # The loss inputs that only the trainer reads, which the datums sent to forward_backward leave out.
    side_channels: frozenset[str]

    def metrics(self, originals: list["tinker.Datum"], result: "tinker.ForwardBackwardOutput") -> dict[str, float]:
        """A microbatch's training metrics, from its datums as they trained (with their side channels) and the result
        of their forward_backward."""
        ...
