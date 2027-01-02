# Transfer: next steps before submission

Set on Jan 3, 2027, after E4, E5, E6 and E8 finished (results in `RUNLOG.md`). Most items need no
new training: they re-analyze or report results that already exist.

| Priority | Task | Training? | Why it matters | Status |
|---|---|---|---|---|
| P0 | Write the draft, one person full time from now | No | A rushed paper costs more than any missing experiment | To do |
| P0 | 5% generic-Chinese control, same five values | Yes | Protects the headline E6 claim | Running (`e6_gen005`) |
| P0 | E2 human validation and response-quality audit | No | The judge has no human check in either language | To do |
| P0 | Report the E4 gap on conflict and on ordinary prompts | No | Scopes the claim to "when values conflict" | To do |
| P0 | Add the two column-average baselines to E5 | No | Shows that averages alone do not explain the prediction | To do |
| P0 | Intervals that resample values as well as scenarios | No | Every E4 and E6 result rests on five values | To do |
| P0 | Plot E6 recovery separately for all five values | No | Shows that the average is not driven by one value | To do |
| P0 | Separate positive and negative spillover recovery | No | Use values outside the panel for the negative side; only 17 of 380 panel cells are negative | To do |
| P0 | Compare E6 effects after removing shared row and column shifts | No | Tests whether value-specific side effects return too | To do |
| P1 | 0% vs. 5% on a second model, with its base model evaluated | Yes | The 0% arm doubles as the E7 test of the main pattern | 0% arm and base running in E7 |
| P1 | Original representation predictor as a short null result | No | It was frozen in advance, so reporting it adds credibility | To do |
| Skip | Additional evaluation languages | Inference | Adds unvalidated judging without a human check | |
| Skip | Additional training seeds | Yes | Five values already have a seed replication | |

## Notes

**5% generic-Chinese control (`e6_gen005`).** The same 5% of rows as `e6_zh005` are in zh-TW, but
they are translations of generic wildchat rows (`genmix:<v>:5` in `prepare_sft.py`) instead of the
value's own rows. The other 95% are the same English rows, with the same seed (43). All five values
use the same 250 generic rows, screened for sexual content, minors, nudity and refusals
(`screen_generic.py`). `e6_language_mixing/analyze.py` then reports:

- `control_share`: the control's gain in the zh-TW direct effect, as a share of the 5% arm's gain.
  Near 1 means zh-TW exposure alone explains the repair, and the E6 claim must change. Near 0
  means the value's own zh-TW rows are needed.
- `zh005_minus_control`: what the value's own zh-TW rows add beyond zh-TW exposure.

Wildchat answers differ from the value data in length and style, so the two arms differ in more
than whether the zh-TW rows carry the value. State this in the paper.

**Shared shifts in E6.** In E8, the English-trained models keep 0.98 of the whole off-target
pattern in zh-TW, but only 0.61 of its value-specific part (`specific_off_kept`). The E6 claim
that side effects return may hold for the shared shift and not for the value-specific part.

**Second model.** E7 already trains the eight values in English on Olmo-3-7B and evaluates the base
model, which covers the 0% arm. The 5% arm still needs the E6 translations applied to Olmo.
Decide after E7 shows whether the main pattern holds on Olmo.
