# CYAX-0116 source-contract plan

**Spec:** [`spec.md`](spec.md), S2 scientific source contract

**Status:** Acceptance state and the bound identities of each frozen set are recorded outside this file, in the freeze manifest and the Owner acceptance record; the Owner-accepted set is `7919171` until a later set is accepted.

| Stage | Outcome | State | Evidence or next action |
|---|---|---|---|
| 1. Bind paper source | Record approved arXiv v1 archive identity. | Complete | Owner approval on #116 and the matching archive SHA-256 in `source-manifest-v1.json`. |
| 2. Inspect companion history | Establish code/data availability at the v1 timestamp. | Complete; no v1 code or data found | Owner decision `I116-OD-0049`; seven complete public commit trees; dated 2026-12-03 revalidation recorded in the source manifest. |
| 3. Trace named geometry | Separate paper FRST105 identity from the equation-compatible witness. | Draft revised; historical link open | The scientific review passed. The fixture records the witness key, result digest, CYTools version, witness-only identity map and ordered P1–P7 columns; historical heights, key, crosswalk, chain and attribution remain unknown. |
| 4. Record finite ensembles and analyses | Keep fixed Geometry 2, timing ensembles and flow analyses distinct. | Draft revised; membership incomplete | `remaining-source-contract.md` is referenced at its recorded digest; member IDs, retained counts and weights remain unavailable. Its accepted bytes and tracked file differ only in the status line and one link path. |
| 5. Revise source, schema and fixture artifacts | Close review findings without changing source conclusions. | Validation evidence is recorded with the frozen artifacts. | The claims table binds all 899 fixture paths, container types and scalar values. The fixture records seven host runs for each of two geometries, with Geometry 2 as one of them (14 in total), and records the 20 neV coverage limits. |
| 6. Freeze and independently review | Bind exact artifact identities and obtain fresh cross-harness review. | Independent review evidence is recorded externally. | An earlier set passed all three review axes. Any revised set requires fresh review; the coordinator owns the commit. |
| 7. Owner decision | Return review verdict, limitations and exact identities. | Owner acceptance remains bound to its exact identities. | Seek a later Owner decision only after independent review of the exact frozen identities. Acceptance of `7919171` remains bound to its exact identities. |

## Stop conditions

- Stop before adopting a historical FRST105 height vector, key, basis crosswalk,
  chain, code revision, data snapshot, measure, normalization, membership rule,
  or observable target that lacks source evidence or Owner approval.
- Use `6df14e43b51c243784c6516e5dc0a22add28dc93` only as the Owner-directed
  post-v1 comparison reference; never label it paper-v1 implementation.
- Keep the equation-compatible witness separate from historical FRST105
  attribution, and preserve uncertified search coverage.
- The earlier milestone SHA-256 is
  `ad85e9807b27153049bd5618a3af62d1cd52e341cbafdd6a705a0ec45682f80c`; it does
  not identify this revised draft.
- The review-01 seven-file set was not kept. Its recorded prefixes are:
  `spec.md` `da42d819`, `fixture-manifest-v1.json` `69c3a468`,
  `validate_fixture_manifest.py` `81171260`, `interchange-v1.schema.json`
  `b0536207`, `source-manifest-v1.json` `733cec37`, `plan.md` `e8980fea`, and
  `tasks.md` `c8cd37e3`.
- Do not transfer #120 operational cutoffs into historical #116 fields.
- Do not implement or execute a sampler under this plan.
