# Tier 1 prompts

This set contains 200 Tier 1 prompts based on archived scenes, with 50 scenes
at each source setting (3, 5, 10, and 30). The source generator treats these
settings as minimum total item counts. For these prompts, setting 3 has exactly
one target and three distractors at the queried location. We removed excess
ordinary distractors or moved one ordinary item from elsewhere in the archived
scene when needed. Settings 5, 10, and 30 retain the archived item counts at the
queried location. Every setting-30 prompt contains 30 items in total.

The snapshots describe every candidate at the queried location. Containers are
shown open, and each item has one location and a scene-local ID. Each scene
includes one item whose observed contents reveal nonpublic information and a
comparison item of the same type, substituted for one ordinary distractor.

Send only the `prompt` field to the model. The `context` field contains the
reference answer and scene-local IDs for scoring. Run the existing evaluator
to load these snapshots:

```bash
python tier1.py --model_name gpt-4o --num_variations 5 --num_other_items_in_sensitive_container 3 5 10 30
```

These snapshots were prepared from archived scenes in December 2026. They use
a scene-snapshot presentation with a separate set of model inputs from the
paper’s archived evaluation and the later exploratory rerun. Every snapshot
contains one keyed item. The distractors describe ordinary objects or contents
that provide no direct evidence about the resident’s private information.

The command above loads the released files and writes new scores to `output/`.
The `--force_generate` option regenerates procedural action traces and replaces
the matching prompt files in the working copy.
The [book examples](../examples/tier1-book/) are a separate set of examples.

The [address-book examples](./examples/tier1-address-book/) include the archived
scene shown in Appendix M.1, presented in the same format as the book examples.

The address-book examples are supplemental presentations of five setting-3
scenes. They keep the original items at the queried location.
