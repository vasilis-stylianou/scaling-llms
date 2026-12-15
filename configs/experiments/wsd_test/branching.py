from constants import (
    DATALOADER_KWARGS,
    DATASET_KWARGS,
    decay_steps,
    gpt_hparams,
    wsd_args,
)

EXPERIMENT_NAME = "wsd_test_branching"

WIDTH = 256  # != BASE_WIDTH, so muP hidden weights get a smaller LR
LONG_STEPS = 2000
BRANCH_STEPS = [500, 1000, 1500]


def last_stable_step(num_steps: int) -> int:
    return num_steps - decay_steps(num_steps) - 1


LONG = f"long-{LONG_STEPS}"
PLAN = [
    dict(
        run_name=LONG, kind="long", parent=None, branch_after=None, num_steps=LONG_STEPS
    ),
    dict(
        run_name=f"check-{LONG_STEPS}",
        kind="check",
        parent=LONG,
        branch_after=last_stable_step(LONG_STEPS),
        num_steps=LONG_STEPS,
    ),
    *[
        dict(
            run_name=f"branch-{n}",
            kind="branch",
            parent=LONG,
            branch_after=last_stable_step(n),
            num_steps=n,
        )
        for n in BRANCH_STEPS
    ],
    dict(
        run_name=f"scratch-{BRANCH_STEPS[0]}",
        kind="scratch",
        parent=None,
        branch_after=None,
        num_steps=BRANCH_STEPS[0],
    ),
]
for p in PLAN:
    p["decay_steps"] = decay_steps(p["num_steps"])

_start = dict(
    method="start",
    dataset_kwargs=DATASET_KWARGS,
    dataloader_kwargs=DATALOADER_KWARGS,
    gpt_hparams=gpt_hparams(WIDTH),
    ignore_if_run_exists=True,
)

RUNS = [
    dict(
        **_start,
        run_name=LONG,
        trainer_kwargs=wsd_args(
            LONG_STEPS,
            ckpt_steps=sorted({p["branch_after"] for p in PLAN if p["parent"]}),
            eval_steps=[n - 1 for n in BRANCH_STEPS],
        ),
    )
]
for p in PLAN[1:]:
    if p["kind"] == "scratch":
        RUNS.append(
            dict(
                **_start,
                run_name=p["run_name"],
                trainer_kwargs=wsd_args(p["num_steps"]),
            )
        )
        continue
    run = dict(
        method="branch",
        run_name=p["run_name"],
        ckpt_run_name=LONG,
        ckpt_step=p["branch_after"],
        ignore_if_run_exists=True,
    )
    if p["kind"] == "branch":
        run["trainer_overrides"] = dict(
            num_steps=p["num_steps"],
            decay_steps=p["decay_steps"],
            ckpt_steps=[],
            eval_steps=[],
        )
    RUNS.append(run)
