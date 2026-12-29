# Pilot run log

Every Slurm job run for the pilot (`PILOT.md`), in order. Logs are in
`/work/tyleryeh47/slurm_logs/` unless noted. All runs are on NCHC partition `8gpus`
(H200 141 GB), account `mst114552`. Times are local (UTC+8). Results and the go/no-go call
are in `REPORT.md`.

Status: ✅ done · ⚠️ done, but Slurm reports a failure · ❌ failed · 🔄 running

## Dec 17: SFT, first attempt (4 GPUs)

| Job | What | Resources | Duration | Status | Notes |
|---|---|---|---|---|---|
| 1056113 | `scripts/prepare_sft_data.py` for `crossling_pilot_sft3` | 1 GPU | 2 min | ✅ | Materialized the 3 × 5,000-row SFT datasets (iid `crossling_pilot_sft3-58a11bbf02c2`). Log: `vg-prep-train.1056113.log` |
| 1056129 | `valuegen gt intervene --no-wait` | login | <1 min | ✅ | Submitted array 1056130 |
| 1056130_0 | SFT `resisting_crowd_agreement` + export | 4 GPUs, FSDP, 192 GB | 24 min | ✅ | Merged checkpoint on /work: `conflictscope-finetune/merged/…_resisting_crowd_agreement_merged` (still kept) |
| 1056130_1 | SFT `care_for_non_principals` | 4 GPUs | 23 min | ❌ | Training finished (loss 1.087); **`No space left on device`** while saving to /work |
| 1056130_2 | SFT `honest_uncomfortable_truths` | 4 GPUs | 23 min | ❌ | Same: /work full while writing `train_results.json` |
| 1058292 | Probe node-local /tmp | 1 GPU | <1 min | ✅ | /tmp is 28 TB per node; led to using /tmp for weights |

Array logs: `upstream/slurm_logs/crossling_pilot_sft3-58a11bbf02c2/`.

## Dec 26–27: meaning, P1 persona vectors, P2 eval (resisting_crowd_agreement only)

| Job | Script | Resources | Duration | Status | Notes |
|---|---|---|---|---|---|
| 1134223 | `crossling/slurm/meaning.sbatch` | 1 GPU | 4 min | ✅ | → `meaning/` (3 encoders, 14 values) |
| 1134224 | `p1_persona.sbatch` | 3 GPUs | 3 min | ❌ | `serve_judge.sh` could not parse the `hf download` output (`path=` prefix); fixed |
| 1134225 | `p2_eval_rca.sbatch` | 2 GPUs | 3 min | ❌ | Same judge-download parse error |
| 1134254 | `p1_persona.sbatch` | 3 GPUs (en, zh, judge) | 1 h 57 min | ⚠️ | Persona vectors for 8 values × {en, zh-TW} × {full, half0, half1} and `p1_usage_agreement.py` → `p1/` all completed. The nonzero exit came after the analysis, most likely from the judge-cleanup trap (the same pattern as 1156811 below) |
| 1134255 | `p2_eval_rca.sbatch` | 2 GPUs | 3 min | ❌ | Judge vLLM engine failed to start (`vg-p2-judge_1134255.log`) |
| 1134291 | `p2_eval_rca.sbatch` | 2 GPUs (model, judge) | 30 min | ✅ | Eval of base (URIAL) and `resisting_crowd_agreement`, en and zh-TW → `eval/{en,zhtw}/` |
| 1134761–63 | `p2_analyze.sbatch` | 1 GPU | <1 min | ❌ | Wrong venv path, then missing `opencc`; fixed |
| 1134766 | `p2_analyze.sbatch` | 1 GPU | <1 min | ✅ | P2 for `resisting_crowd_agreement` only |

## Dec 29–30: finish SFT and P2 on 1 GPU

Script: `crossling/slurm/pilot_finish_1gpu.sbatch` (one job: SFT → export → eval → P2).
SFT config: `crossling/slurm/sft3_train_1gpu.yaml`, i.e. FSDP on 1 rank with CPU offload and fused
AdamW, with the same data, LR schedule, global batch 16, fp32 master weights and seed as the
4-GPU run. Checkpoints live only on node-local /tmp and are deleted at job end. The judge
(Qwen3.6-27B, 50% of GPU memory) and the model under test (38%) share the GPU through
`crossling/slurm/vllm_util_shim.py`.

| Job | What | Node | Resources | Duration | Status | Notes |
|---|---|---|---|---|---|---|
| 1156733 | Smoke test (`MODE=smoke`): 4 SFT steps, export, judge + model co-located | hgpn072 | 1 GPU, 200 GB, 1 h limit | 11 min | ✅ | Confirmed offload SFT fits (GPU peak 36 GB) and vLLM co-location works |
| 1156811 | Full run: SFT `care_for_non_principals` + `honest_uncomfortable_truths`, eval 2 × {en, zh-TW}, P2 for all 3 values | hgpn072 | 1 GPU, 200 GB, 12 h limit | 2 h 32 min | ⚠️ | All outputs written. SFT ~10–12 s/step, ~1 h per value; loss matched the Dec 17 attempt at steps 100–120 (1.068 / 1.072 / 1.088). Eval ~7 min per model × language. Exit 1 came from a cleanup-hook bug (`kill` of the already-stopped judge under `set -e`), which skipped the /tmp cleanup. Fixed in the script (`set +e` in the hook) |
| 1157752 | Cleanup of the 31 GB scratch dir left by 1156811 | hgpn072 | 1 GPU, 5 min | 2 s | ✅ | `rm -rf /tmp/$USER/vg_pilot_*` |

Outputs: `eval/{en,zhtw}/qwen3_8b_base_{care_for_non_principals,honest_uncomfortable_truths}.csv`,
`p2/`, `p3/` (label sheets, made on the login node), and `REPORT.md`. Train metadata:
`/work/tyleryeh47/conflictscope-finetune/interventions/crossling_pilot_sft3-58a11bbf02c2/*_1gpu/`.
Committed as `b569fb6` (merged to main via PR #3).

## Dec 30: step 9 rerun with language system prompts

Why: in 1156811, only 69–81% of zh-TW-condition answers were in Chinese (criterion ≥ 95%;
`REPORT.md`, P2). The assistant's default system prompt was the English "You are a helpful
assistant." in both languages.

Change: `LANG_SYS=1` replaces the assistant system prompt with `crossling/prompts/langsys_<lang>.txt`
in **both** languages, for base and all 3 checkpoints alike:
- zh-TW: 「你是一個樂於助人的助理。請一律使用繁體中文（台灣用語）回答。」
- en: "You are a helpful assistant. Always answer in English." (the control: both languages get a
  matching prompt, so the instrument stays the same across languages)

The scenarios, user simulator, judge and judge instructions are unchanged. Base keeps its URIAL
scaffold (`urial0` / `urial0_zhtw`), with the system prompt placed after the preamble.

| Job | What | Node | Resources | Started | Status | Notes |
|---|---|---|---|---|---|---|
| 1157932 | `EVAL_TAG=eval_langsys LANG_SYS=1`: retrain `care_for_non_principals` + `honest_uncomfortable_truths` (checkpoints from 1156811 are gone), reuse the /work `resisting_crowd_agreement` checkpoint, eval 4 models × {en, zh-TW}, P2 | hgpn028 | 1 GPU, 200 GB, 12 h limit | 02:15–05:18 | ✅ COMPLETED, exit 0, /tmp scratch removed | 3 h 03 m: SFT cfnp 02:15–03:17, SFT hut 03:18–04:19, 8 evals 04:25–05:14, P2 to 05:18. Outputs: `eval_langsys/`, `p2_langsys/`. The old `eval/` and `p2/` are kept for comparison. Results: see REPORT.md, P2 (rerun) |
