# Sampler and batching optimization

Optimize useful work per **end-to-end wall second** subject to unchanged sampling and an independent quality check. Decide first whether the problem is expensive padded batches, an idle accelerator, uneven ranks, or slow progress to the target metric. Capture a representative training window including long examples, evaluation and checkpointing. Keep a separate stress set for rare shapes.

## 1. Freeze the sampling policy before changing layout

Separate **which draws** the sampler selects from **how draws are grouped**. Keep weights, replacement, curriculum, epoch boundaries, seeds, exclusions and the train/validation split fixed. Materialize a manifest from the intended reference sampler before collation. Audit A and B against that manifest independently. Agreement between two broken loaders can hide the same dropped tail.

- Assign a unique draw ID to each occurrence, including repeats. Record source ID, post-transform length, useful units, compatibility bucket, joint stratum (task × difficulty × conditioning mode, extended with language/domain as needed), and a fingerprint of realized augmentation, crop, loss mask and weights. Derive randomness from the draw and epoch, independent of worker, rank and batch order. Verify actual values after collation.
- Default to the **same draws at each optimizer update**, including gradient accumulation. Keep the ordered update sequence. Shuffle only the layout inside each update. Preserve partial batches. Reject lost, substituted, truncated or extra draws, including silent retries, distributed padding duplicates and accidental replacement. Log intended repeats separately. Resume from the consumed update and sampler/RNG state, then replay the next several updates against an uninterrupted run.
- Check the target distribution itself. For each epoch, rolling window of updates and rank, compare counts, valid units and effective loss weights per joint stratum, tail quantiles, repeat rates and longest gaps between rare examples. Compare the aggregate with intended mixture weights and historical seed variation. Predeclare coverage minima and tolerances. Missing required cells or inadequate support block acceptance. Inspect actual batch-level mode assignment and in-batch label/negative composition.
- If the baseline has only one indivisible batch per update, reordering that batch alone cannot reduce its maximum length. Test splitting it with gradient accumulation, or explicitly open a **different experiment**. Moving examples across updates, changing replacement or task weights, filtering tails, or changing the curriculum changes the training trajectory. For that experiment retain the full draw multiset for a layout-only epoch comparison, audit short windows and schedule alignment, run new convergence trials and report all differences. The strict update adapter below deliberately rejects it.

## 2. Find a candidate worth timing

| Observation | First change to test | What could erase the gain |
|---|---|---|
| Large within-batch length spread | Bucket compatible examples by realized length within the update. Start with quantiles from training metadata, split expensive tails, randomize ties and microbatch order. | Too many tiny buckets, CPU sorting, or shape recompiles |
| Short inputs underfill memory | Let short batches grow under calibrated count, padded length and attention caps. Reduce long-batch count instead of lowering every batch size. | More backward launches or smaller matrix kernels |
| Ranks wait at collectives | Balance estimated **total** cost per rank per update, then profile actual slowest-rank time. | Uneven microstep counts, stragglers, or skewed rank-local data |
| Accelerator waits for the next batch | Profile storage, decoding, augmentation, collation and queue wait separately. Cache cheap length metadata and bound lookahead. | Cache misses, host RAM pressure, worker contention |
| Shape churn after bucketing | Test a small set of rounded lengths. Charge extra padding against recompilation and kernel reuse. | Long-tail overflow and cold compilation |

For a padded batch of size n with maximum executed length L, cap n, nL and nL² together per compatibility class. Include rounding to kernel multiples and extra dimensions (channels, feature bins, streams) in the actual budget. Fit limits on the target stack using [the memory stress procedure](memory-and-pipeline.md#3-shape-aware-batch-caps-and-pre-flight-stress-gate). Reject or explicitly route an oversized singleton. Never truncate it to win a benchmark. Tune one variable at a time on development traces and confirm on held-out traces.

For packing, verify segment boundaries, attention isolation, reset positions, target shifts, ignored labels and loss denominators. Compare unpacked outputs and gradients for each original example, including boundary tokens. Count sum of squared lengths as a cost proxy only for kernels that skip cross-segment work. The template models padded single-rank execution only.

## 3. Run the template

From the skill directory:

```sh
python3 templates/probe_sampler.py
python3 templates/bench_ab.py --device cpu --factory probe_sampler:DemoRunner --rounds 5 --warmup 2 --steps 10
```

The standard-library demo groups lengths 2, 5, 30, 3, 25, 28. Both plans contain 93 units. Padded slots (including valid positions) fall from 174 to 105. The optional PyTorch demo trains a tiny masked regression model and includes planning overhead. Neither demo estimates speed on your model.

Adapt [probe_sampler.py](../templates/probe_sampler.py) to your loader:

```python
from probe_sampler import Caps, Draw, audit, regroup, work_id

# One list of Draw objects per optimizer update, before grouping.
caps = {"mono": Caps(count=3, linear=90, square=2700)}  # toy limits
plans = [regroup(draws, caps, seed=seed + step)
         for step, draws in enumerate(manifest)]
# Feed each plan to the loader. Rebuild Draw records from consumed microbatches.
report = audit(manifest, observed_updates, caps=caps)
```

Use a separate manifest and observed record collection. The audit compares every recorded field per occurrence and reports count and useful-unit histograms, ideal padded slots and an attention proxy. Set Caps.multiple to the actual padding multiple (default 1) and pass caps to audit for rounded budget checks. Verify kernel shapes independently, especially for fixed bucket ceilings. Omitted metadata cannot be checked. The planner assumes additive losses, positive integer lengths and positive useful units per draw. Adapt it before using zero-weight samples or non-additive objectives.

With [bench_ab.py](../templates/bench_ab.py), make one runner step equal one optimizer update. In runner.data(i), fetch the whole update on the host and return work_id(observed_microbatches) for **both** arms. This preserves the existing ordered work_sha256 check while ignoring internal layout. The demo uses generated metadata because its toy collator does no filtering. Real adapters must check consumed records and warmup separately. Include grouping in the timed path or charge offline planning and cache construction over their actual reuse horizon.

## 4. Preserve the training objective

For an additive loss, recover the original reduction exactly. If the baseline averages over valid targets, compute the total valid target count D across the **whole update**. Backpropagate each microbatch's summed valid losses divided by D. With microbatches of 10 and 90 targets, their mean losses carry weights 0.1 and 0.9. Equal weighting would give one target in the smaller batch nine times the weight of one in the larger batch.

- For a per-example mean, sum per-example losses and divide by the example count. Preserve each task's separate denominator and coefficient for multi-task losses. Reproduce the original handling of ignored labels, zero denominators and weighted reductions. Do not divide again in an accumulation wrapper. Apply regularization, unscale, gradient clipping, optimizer, scaler, scheduler and EMA updates at the original cadence.
- Start from identical model and optimizer state. On a small feasible update, compare FP32 loss, every parameter gradient (including missing gradients), persistent buffers and the post-step parameters against the reference. Fix per-draw stochastic masks or disable stochastic layers for this diagnostic. Set tolerances before comparing. Repeat with production precision and the actual tail shapes. Check for skipped updates and non-finite gradients.
- BatchNorm statistics, in-batch negatives, batch-level augmentations, MoE capacity limits and batch-dependent dropout streams can change when membership changes. Preserve the original grouping for coupled components or classify the trial as value-changing. A draw digest cannot prove equivalence of these operations.
- **Distributed extension**: form the global update first, shard each occurrence exactly once, then gather consumed IDs to verify it. For standard DDP averaging gradients over R ranks, sum the denominator across ranks and backpropagate each local sum times R/D_global. Re-derive this scaling for custom reductions. Use no_sync around both forward and backward on nonfinal microsteps. Every rank must reach a matching final synchronized backward with compatible parameter usage. Match any other collective calls, including SyncBatchNorm. Prefer equal microstep counts unless collective schedules are proven safe. Check against a single-rank reference before benchmarking.

## 5. Accept or reject the change

1. **Work and distribution** — Require the manifest audit, effective-weight checks, restart replay and coverage checks above. Track both the intended mixture and actual exposure. A biased baseline is a separate issue to fix and rebaseline.
2. **Throughput** — Run at least five paired AB/BA rounds in fresh processes with identical stack, model state, seed, update schedule and replay per pair. Synchronize devices at measurement boundaries. Use total valid frames, non-padding tokens or completed examples divided by elapsed wall time, counting each global draw once and using the slowest rank's elapsed time. Include sampling, reads, collation, H2D, training, communication, updates, evaluation and saves at production frequency. Report cold startup, compilation and cache preparation separately and include them once in full-run cost. If the window excludes periodic work, label the result training-only and verify a representative full run before adoption. Do not claim speed from synchronized breakdown runs.
3. **Reliability** — Report paired gains and signs, median, update latency p50/p95/p99, microbatch counts, padding, loader wait, recompiles, per-rank imbalance, peak allocated/reserved memory and tail stress results. Set a minimum worthwhile gain in advance. Mixed signs, ties or unresolved noise are inconclusive. Reject OOMs, unstable tails or loss of headroom. Check whether preprocessing or extra launches consumed the saved compute.
4. **Convergence** — From matching initial checkpoints run at least three independent paired seeds, more if uncertainty is large. Use the same held-out evaluation set, decoding, EMA policy and checkpoints at equal updates and useful work. Predeclare a primary metric, quality target, non-inferiority margins, confidence level and per-slice vetoes for long, rare and hard examples. Compare early, middle and final metrics and wall time to the same sustained target. Keep failed or unreached runs visible. For each metric orient paired differences so positive is better. Require a lower confidence bound over independent seed pairs above the negative margin, with a prespecified treatment of multiple slices. Do not treat batches as independent seeds. Too few seeds or examples to resolve the margin means **inconclusive**. A shorter time per update cannot justify worse time to target.
5. **Decision** — Adopt only if every gate passes. Otherwise keep the reference. Report the failed check, isolate one change and rerun. Retest combined optimizations against both the baseline and best single change.

Record the commit, stack, seeds, sampler configuration, draw digest per update, coverage and weight deltas, timing scope, paired throughput, time to target and quality bounds with the decision. Keep evaluation examples out of sampler tuning.
