"""Ablation matrix of v2. Prints one training command per variant; nothing is run.

python -m experiments.grey2rgb.v2.ablations --list
python -m experiments.grey2rgb.v2.ablations --data /data/train --teacher-checkpoint ckpt/dino --steps 100000 --seeds 42 43 44

Every variant is a set of ``--set`` overrides on top of the same preset, data split, step budget and seeds.
``ctx_full`` is the reference of the matrix; each other row changes one thing relative to a neighbor
(what it isolates is stated in ``ABLATIONS``). The v1 baseline is trained with the v1 CLI, not listed here.
"""

import argparse

TEACHER = ["semantic.teacher=dino"]  # + semantic.checkpoint from the command line
SEMANTIC = TEACHER + ["loss.perceptual_weight=0.1", "loss.distill_weight=0.2"]
AUGMENT = ["augment.enabled=true"]

# name: (what it isolates, overrides, needs_teacher, init)
ABLATIONS = {
    # --- recipe vs architecture -------------------------------------------------------------------------
    "res_v2recipe": (
        "v1 architecture + v2 recipe (augment, perceptual): is the recipe alone enough?",
        ["model.name=resunet", *AUGMENT, *TEACHER, "loss.perceptual_weight=0.1"],
        True,
        None,
    ),
    "res_param_matched": (
        "v1 architecture widened to the parameter count of v2 (small preset: 53M vs 55M): is it just capacity?",
        ["model.name=resunet", "model.base_channels=60"],
        False,
        None,
    ),
    "ctx_arch_only": ("v2 architecture, v1 recipe: is the architecture alone enough?", [], False, None),
    # --- architecture components ------------------------------------------------------------------------
    "ctx_depth0": (
        "no global module, only refine + after_context: the local strengthening in isolation",
        ["model.context_depth=0"],
        False,
        None,
    ),
    "ctx_no_scene": (
        "transformer bottleneck without scene tokens / decoder fusion: do scene tokens matter?",
        ["model.scene_tokens=0"],
        False,
        None,
    ),
    "ctx_bottleneck_only": (
        "global only at 1/16, no decoder fusion: does hierarchical injection matter?",
        ["model.fusion_stages=0"],
        False,
        None,
    ),
    "ctx_no_refine": (
        "no full-resolution refine stage: contribution of the local reinforcement",
        ["model.refine_blocks=0"],
        False,
        None,
    ),
    "ctx_depth2": ("2 context blocks: capacity sweep", ["model.context_depth=2"], False, None),
    "ctx_depth8": ("8 context blocks: capacity sweep", ["model.context_depth=8"], False, None),
    # --- recipe components on top of the architecture ---------------------------------------------------
    "ctx_perceptual": ("+ semantic perceptual loss", [*TEACHER, "loss.perceptual_weight=0.1"], True, None),
    "ctx_distill": ("+ scene distillation from the SSL teacher", [*TEACHER, "loss.distill_weight=0.2"], True, None),
    "ctx_aug": ("+ luminance augmentation", AUGMENT, False, None),
    "ctx_full": (
        "everything: architecture + perceptual + distill + augment (reference)",
        [*SEMANTIC, *AUGMENT],
        True,
        None,
    ),
    "ctx_full_random_teacher": (
        "reference with a random frozen teacher: gain from SSL knowledge vs. extra supervision",
        [*SEMANTIC, *AUGMENT, "semantic.random_init=true"],
        True,
        None,
    ),
    # --- initialization ---------------------------------------------------------------------------------
    "ctx_full_warm_v1": (
        "reference, warm-started from the v1 checkpoint (stage-wise unfreezing)",
        [*SEMANTIC, *AUGMENT, "train.freeze_init_steps=2000", "train.init_lr_mult=0.3"],
        True,
        "v1",
    ),
    "ctx_full_pretrain": (
        "reference, initialized from masked-luminance pretraining",
        [*SEMANTIC, *AUGMENT],
        True,
        "pretrain",
    ),
}


def command(name, overrides, init, args, seed) -> str:
    sets = [
        f"train.output_dir=runs/ablations/{name}_s{seed}",
        f"train.seed={seed}",
        f"train.max_steps={args.steps}",
        *overrides,
    ]
    if any(o.startswith("semantic.teacher") for o in overrides):
        sets.append(f"semantic.checkpoint={args.teacher_checkpoint}")
    init_arg = {"v1": f" --init-from {args.v1_checkpoint}", "pretrain": f" --init-from {args.pretrain_checkpoint}"}.get(
        init, ""
    )
    return (
        f"python -m experiments.grey2rgb.v2.train --preset {args.preset} --data {args.data}{init_arg} "
        f"--set {' '.join(sets)}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="show the variants and what each isolates")
    parser.add_argument("--data", default="/data/train")
    parser.add_argument("--preset", default="small")
    parser.add_argument("--steps", type=int, default=100_000)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--teacher-checkpoint", default="PATH_TO_TEACHER")
    parser.add_argument("--v1-checkpoint", default="runs/v1/best.pt")
    parser.add_argument("--pretrain-checkpoint", default="runs/grey2rgb_v2_pretrain/last.pt")
    args = parser.parse_args()

    for name, (purpose, overrides, _, init) in ABLATIONS.items():
        if args.list:
            print(f"{name:22s} {purpose}")
            continue
        for seed in args.seeds:
            print(command(name, overrides, init, args, seed))


if __name__ == "__main__":
    main()
