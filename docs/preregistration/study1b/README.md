# Study 1b pre-registration addendum, frozen under the tag `cp1c-1b-freeze`

- `HeteroRAG_Study1b_Addendum_v0_4.md`: the study 1b pre-registration addendum, v0.4, freeze point 1 (T1).
- `SHA256SUMS`: its sha256 (check with `shasum -a 256 -c SHA256SUMS` or `sha256sum -c SHA256SUMS`).

The author approved the addendum as written at the hash in `SHA256SUMS`, and it is stored here byte for byte as
approved. The approval is recorded by the tag `cp1c-1b-freeze`, whose date is the date of approval. The tag names
the commit that adds this folder on the branch `study1b`, made from `cp1c-ext-freeze` (commit
1aa70138895b5bdf002c648cf60798847e186226). That commit changes no other file: the texts frozen under
`cp1c-lite-freeze` (the folder above), the pipeline, its prompts, checks and thresholds are unchanged.

Study 1b's code and shapes come later, under the tags `cp1c-1b-code` (T2) and `cp1c-1b-shapes` (T3), as section 0a
of the addendum sets out. No study 1b run starts before `cp1c-1b-freeze`.
