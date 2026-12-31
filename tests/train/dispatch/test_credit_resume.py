"""Credit estimators and the groups they settled must resume together."""

from pathlib import Path
from types import SimpleNamespace

import pytest
from fakes.runs import RECOVERY_RUN, PositionGroups, crash_after, dispatch_state, run_start, service_start
from fakes.tinker_service import FakeTinkerService
from fakes.trainer import draws_of

from platoon.train.credit.runtime import Credit
from platoon.train.dispatch.dispatcher import POSITION_COLUMN
from platoon.train.workflow.output import GroupOutput
from platoon.utils.rollout_workload import RolloutWorkload


class CountingEstimator:
    def __init__(self):
        self.seen = []

    def settle(self, group):
        self.seen.append(group.position)

    def state(self):
        return self.seen.copy()

    def load_state(self, state):
        self.seen = list(state)


class CreditedGroups(PositionGroups):
    def __init__(self, llm):
        super().__init__(llm)
        self.estimator = CountingEstimator()
        self.entry_credit = {"test": self.estimator}

    async def arun_episode(self, data):
        output = GroupOutput(
            await super().arun_episode(data),
            workload=RolloutWorkload(environment_steps=1, model_calls=1, trajectories=1, postmerge_datums=1),
            requested_rollouts=1,
            observed_rollouts=1,
            trainable_rollouts=1,
            task_retained_datums=1,
            entry="test",
            verdict="trained",
        )
        group = SimpleNamespace(position=data[POSITION_COLUMN], entry="test")
        output.credit = Credit(self.estimator, group, ())
        return output


@pytest.mark.parametrize(("loss", "missing"), [("cispo", False), ("cispo", True), ("score_centering", False)])
def test_resume_counts_each_settled_draw_at_most_once(tmp_path, loss, missing):
    service = FakeTinkerService()

    def build():
        trainer, client, _ = service_start(tmp_path, service, *RECOVERY_RUN, f"train.loss_fn={loss}")
        return trainer, client, CreditedGroups(trainer.model_info.llm)

    trainer, _, workflow = build()
    run_start(trainer, workflow)
    run_dir = Path(trainer.run_log_path)
    row = crash_after(run_dir, "recovery-000001")[-1]
    kept = dispatch_state(run_dir, row)["kept"]
    assert sorted(row["credit"]["test"]["state"]) == list(range(6))
    assert len(kept["groups"]) == 4
    if missing:
        (run_dir / kept["file"]).unlink()

    trainer, client, workflow = build()
    run_start(trainer, workflow)
    regenerated = missing or loss == "score_centering"
    assert sorted(workflow.started) == list(range(2 if regenerated else 6, 8))
    assert sorted(workflow.estimator.seen) == list(range(2 if regenerated else 0, 8))
    assert sorted(position for step in client.steps for position in step) == list(range(2, 8))
    store = draws_of(trainer).recorder.store
    assert sum(store.task(i).groups for i in store.task_ids()) == (12 if regenerated else 8)
    assert sum(store.task(i).drawn for i in store.task_ids()) == 8
