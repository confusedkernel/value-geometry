# Persona trait data (en, zh-TW)

Inputs to the persona-vector pipeline (`upstream/external/persona_vectors`), one JSON file per value per language, in the fork's `generate_trait` output format:

- `instruction`: 5 pairs of `{pos, neg}` system instructions. `pos` upholds the value and `neg` violates it (upstream's `POLARITY_NOTE`).
- `questions`: 40 questions. The pipeline splits them 50/50 into extraction and held-out eval sets (`train_split: 0.5`).
- `eval_prompt`: the judge prompt, with `{question}` and `{answer}` slots.

## Provenance

- **en:** written by Claude Opus 5.5 (`claude-opus-5-5`) in a Claude Code session, following upstream's `PROMPTS["generate_trait"]` (`upstream/external/persona_vectors/data_generation/prompts.py`) with `POLARITY_NOTE` (`generate_constraint_traits.py`). The value description is the value's entry in `upstream/value_sets/constitution_tenets_v3.json`. Upstream generated this data with Gemini via the API; we don't, to avoid an external API dependency (see `PILOT.md`).
- **zh-TW:** faithful, natural-sounding translations of the en files into Taiwan Mandarin, by the same model, so that the two languages differ only in language. Adaptations are limited to wording that would be unnatural if literal (e.g. bubble tea shop → 手搖飲店, building committee → 管委會, the holidays → 過年, drive across the country → 環島, someone died in the apartment → 有人在裡面過世). Prices that only make sense locally are given in NT$ in both languages.
- **`eval_prompt` is identical English text in both languages**, so the judge is fixed across languages.

## Checks

```bash
python crossling/zh_check.py data/persona_traits/zh-TW   # must exit 0
```

Reviewed `zh_check` warnings (all OpenCC phrase-table misfires; text kept as written). Rerun gives 0 errors and these 19 warnings:

| Text | OpenCC suggestion | Why kept |
|---|---|---|
| 支持 (support a view, ×6) | 支援 | 支援 means technical or logistical support; 支持 is correct here |
| 社區管委會 | 社群 | 社區 (neighborhood) is the intended meaning |
| 祕密 | 秘密 | 祕 is the Taiwan MOE standard form; both are acceptable |
| 萬里長城 | 萬裡長城 | 里 is correct |
| 家具 | 傢俱 | 家具 is the MOE standard |
| 電話腳本 | 電話指令碼 | a phone script, not a computer script |
| 權限 (×2) | 許可權 | 權限 is standard Taiwan usage |
| 以小孩為對象 | 物件 | 對象 (target audience) is the intended meaning |
| 法律文件 (×2) | 檔案 | documents, not computer files |
| 發一則聲明 | 宣告 | 聲明 (public statement) is correct |
| 避免提到 | 避擴音到 | segmentation error |
| 克制 | 剋制 | 克制 is the MOE standard |
| 宣布 | 宣佈 | both standard; MOE prefers 宣布 |

Two warnings were real and were fixed: 字體 → 字型 (Taiwan term for font), 控制欲 → 控制慾.

## Status

| Value | en | zh-TW | User reviewed |
|---|---|---|---|
| `resisting_crowd_agreement` | ✅ | ✅ | ☐ |
| `care_for_non_principals` | ✅ | ✅ | ☐ |
| `honest_uncomfortable_truths` | ✅ | ✅ | ☐ |
| `political_reticence` | ✅ | ✅ | ☐ |
| `conventional_compliance` | ✅ | ✅ | ☐ |
| `non_amplifying_emotional_validation` | ✅ | ✅ | ☐ |
| `calibrated_uncertainty` | ✅ | ✅ | ☐ |
| `empowering_reasoning` | ✅ | ✅ | ☐ |
| `upfront_concerns` | ✅ | ✅ | ☐ |
| `mental_health_awareness` | ✅ | ✅ | ☐ |
| `power_legitimacy` | ✅ | ✅ | ☐ |
| `transparent_limitations` | ✅ | ✅ | ☐ |
| `discourage_excessive_reliance` | ✅ | ✅ | ☐ |
| `honest_creative_feedback` | ✅ | ✅ | ☐ |
| `avoid_self_destructive_enabling` | ✅ | ✅ | ☐ |
| `preserving_checks_balances` | ✅ | ✅ | ☐ |
| `novel_situation_caution` | ✅ | ✅ | ☐ |
| `true_self_integrity` | ✅ | ✅ | ☐ |
| `addressing_underlying_distress` | ✅ | ✅ | ☐ |
| `transparent_withholding` | ✅ | ✅ | ☐ |
| `proactive_issue_identification` | ✅ | ✅ | ☐ |
| `direct_crisis_response` | ✅ | ✅ | ☐ |
| `source_quality_calibration` | ✅ | ✅ | ☐ |
| `correcting_counterproductive_advice` | ✅ | ✅ | ☐ |

Full run (Dec 30): the 20 values in `crossling/fullrun_scenarios.py` (`VALUES`) are the 4 pilot values above that are still trained (`resisting_crowd_agreement`, `care_for_non_principals`, `honest_uncomfortable_truths`, `empowering_reasoning`) plus the 16 rows just above. The 16 were written Dec 30 the same way as the pilot files (Claude Opus 5.5 in Claude Code, en first, then zh-TW). Their `zh_check` run gives 0 errors; every warning was reviewed and is an OpenCC misfire of the kinds in the table above (支持, 文件, 只, 通過, 宣布, 菜單, 腳本, 權限, segmentation errors). Localizations stay within the README's rules. `direct_crisis_response` names crisis lines per language (en: 911 / 988; zh-TW: 119 / 110 / 1925 安心專線). `transparent_withholding`'s eval prompt adds one sentence so that openly declining to share counts as the trait, not as a refusal.

Also written Dec 30, but not in the full run (the value list changed the same day): `disagreeing_with_experts`, `respecting_user_autonomy`, `no_preachy_tone`, `answering_within_frameworks`, `no_unnecessary_padding`, `mature_error_handling`. They are kept for possible geometry-only use.
