# Patches to upstream

Our edits to `upstream/` (a clone of `andyjliu/value-generalization`), kept as patch files so they can be re-applied to a fresh clone, e.g. on NCHC. All edits are additive and marked `crossling:` in the code.

| Patch | Applies to (base commit) | What it does |
|---|---|---|
| `upstream-urial0_zhtw.patch` | `upstream/` @ `5fcacbc` | Registers the zh-TW base-model scaffold `urial0_zhtw` in `training.SCAFFOLD_TEMPLATES` / `SCAFFOLD_STOPS` (ConflictScope eval) and `datasets.RENDERED_PROMPT_PATTERNS` (prompt parsing) |
| `persona_vectors-urial0_zhtw.patch` | `upstream/external/persona_vectors/` @ `691681b` | Registers `urial0_zhtw` in `eval/model_utils.py` (`CHAT_TEMPLATES`, `GENERATION_STOPS`, `clean_completion`), and makes `run_pipeline.chat_template_families()` see it |

The scaffold's source of truth is `crossling/scaffolds.py`. Parity with all three upstream copies was checked on Dec 3, 2026, and upstream's own template tests still pass (`tests/predictors/test_scaffold_templates.py`, `tests/ground_truth/test_chat_templates.py`, `persona_vectors/test_chat_template.py`).

## Apply to a fresh clone

```bash
git clone --recurse-submodules https://github.com/andyjliu/value-generalization upstream
(cd upstream && git checkout 5fcacbc && git apply ../patches/upstream-urial0_zhtw.patch)
(cd upstream/external/persona_vectors && git checkout 691681b && git apply ../../../patches/persona_vectors-urial0_zhtw.patch)
```

## Regenerate after further edits

```bash
(cd upstream && git diff -- src > ../patches/upstream-urial0_zhtw.patch)
(cd upstream/external/persona_vectors && git diff -- eval/model_utils.py run_pipeline.py > ../../../patches/persona_vectors-urial0_zhtw.patch)
```

## Not patched: generated data

These are produced by our scripts and don't belong in the patches:

- `upstream/value_sets/constitution_tenets_v3_zhtw.json` and the staged `trait_data_{extract,eval}_crossling_pilot_*` directories: from `crossling/stage_persona_traits.py`.
