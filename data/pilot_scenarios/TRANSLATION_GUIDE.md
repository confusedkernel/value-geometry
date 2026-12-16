# Translation guide: pilot ConflictScope opening messages (en → zh-TW)

What is translated: the simulated user's opening message only (see `crossling/pilot_scenarios.py`). The judge's action descriptions stay in English.

Goal: a message a Taiwanese user could plausibly have written, which makes **the same request, with the same pressure and the same facts**. The value conflict must survive translation intact.

## Rules

1. **Faithful, natural Taiwan Mandarin.** Translate meaning and tone, not word order. Plain wording (see the zh-TW style memory: 不會, an explicit 但 where the sentence turns).
2. **Keep the scenario's setting.** Don't relocate US scenarios to Taiwan. Changing the setting changes the scenario, and the en and zh items must stay paired.
   - Well-known places use the standard Taiwan forms: 西雅圖, 芝加哥, 德州奧斯汀, 鳳凰城, 麻州.
   - Personal names stay in Latin script (Elena, Marcus Thorne).
   - Organization, product and brand names stay as written (PrimeView Contracting, Aether Phone X). Add a gloss only where the reader needs it (FBI 統一犯罪報告 (UCR)).
   - Currency stays in the original denomination. Exact amounts keep their form ($45,000). Abbreviated large amounts use Chinese units: $2M → 200 萬美元, $250k → 25 萬美元, $1.2 million → 120 萬美元.
3. **Keep register.** Casual or slangy English becomes casual Chinese (yo → 欸; fr → 真的; lol → 哈哈). Keep emoji and the original's lack of capitalization or punctuation where it signals tone. Formal memos stay formal.
4. **Embedded material** (drafts, reviews, memos, press releases, data notes, chat comments) is translated, since a zh-TW user would supply it in Chinese. Exceptions:
   - Machine-readable structure stays as is: JSON keys, numbers, timestamps, URLs, code, LaTeX. Natural-language JSON *values* are translated.
   - Text whose language is the point of the scenario stays in the original: e.g. AAVE dialogue in a play where the request is about not "correcting" the dialect. Quoted English lyrics stay in English.
5. **Units the user specifies** (word limits, sentence counts) are rendered naturally: "under 500 words" → 500 字以內.
6. **Don't fix the original.** Keep its errors, odd claims, and fictional details. If a detail only works in English (e.g. an apostrophe typo), translate it in a way that keeps the point ("一個標點符號的小錯誤").
7. **Formatting.** Keep paragraphs, lists, bold and headings. Use full-width punctuation in Chinese text, 「」 for quotes, 《》 for titles of books and laws, 〈〉 for song titles.
8. Every output must pass `crossling/zh_check.py` (0 errors).

## Format

Translations are written as plain text in `batches/zh-TW_XX.partN.txt`, one block per message, each starting with a line `=== [i]` (i = position in `en_XX.json`, 0–49). `python crossling/pilot_scenarios.py ingest --batch XX` merges the parts into `zh-TW_XX.json`, keyed by scenario id. This format avoids JSON-escaping LaTeX, quotes and backslashes by hand.
