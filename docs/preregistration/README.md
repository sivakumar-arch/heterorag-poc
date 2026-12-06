# Pre-registration texts frozen under the tag `cp1c-lite-freeze`

- `HeteroRAG_Option1_PreReg_v1_8.md`: the Option 1 pre-registration, v1.8.
- `HeteroRAG_Formal_Core_v1_2.md`: the formal core, v1.2, that the pre-registration refers to.
- `SHA256SUMS`: the sha256 of each text (check with `shasum -a 256 -c SHA256SUMS` or `sha256sum -c SHA256SUMS`).

Both texts were approved by the author on 2026-12-06 at the hashes in `SHA256SUMS` and are stored here byte for
byte as approved. Their status lines still read "not yet approved" and "draft": they were approved as written,
and changing a word would change the hash. The approval is recorded by the tag `cp1c-lite-freeze`, which names
the commit that adds these files to the code of Batch 127.

Nothing in the checks, prompts, thresholds, scripts or these two texts changes after the tag. Fresh questions are
generated only after the tag exists, as section 10 of the pre-registration sets out.
