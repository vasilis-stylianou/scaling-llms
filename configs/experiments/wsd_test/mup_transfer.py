from itertools import product

from constants import DATALOADER_KWARGS, DATASET_KWARGS, gpt_hparams, wsd_args

EXPERIMENT_NAME = "wsd_test_mup_transfer"

NUM_STEPS = 1000
WIDTHS = [128, 256, 512, 1024]
LOG2LRS = [-11, -10, -9, -8, -7]

RUNS = [
    dict(
        method="start",
        run_name=f"width={width}_log2lr={log2lr}",
        dataset_kwargs=DATASET_KWARGS,
        dataloader_kwargs=DATALOADER_KWARGS,
        gpt_hparams=gpt_hparams(width),
        trainer_kwargs=wsd_args(NUM_STEPS, lr=2.0**log2lr),
        ignore_if_run_exists=True,
    )
    for width, log2lr in product(WIDTHS, LOG2LRS)
]
