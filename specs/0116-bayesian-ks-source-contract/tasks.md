# CYAX-0116 source-contract tasks

**Status:** Acceptance state and the bound identities of each frozen set are recorded outside this file, in the freeze manifest and the Owner acceptance record; the Owner-accepted set is `7919171` until a later set is accepted.

This file does not replace CYAX #116 live status or constitute scientific
acceptance.

| ID | Outcome | State | Evidence / remaining work |
|---|---|---|---|
| T-001 | Record owner-approved paper v1 identity and verify its archive digest. | Complete | SHA-256 `e80d5707bd1da06d1312d44e0362941b66f9c8cc88d4a06962fbb7b1ef93a43b`. |
| T-002 | Determine public companion-code history at the paper-v1 timestamp. | Complete | Owner decision `I116-OD-0049` confirms no paper-v1 code; `6df14e43` is post-v1 comparison only. The dated seven-tree revalidation is bound in `source-manifest-v1.json`. |
| T-003 | Determine whether the public companion history contains the data used for v1. | Complete; identity unavailable | No tracked data path, named FRST105 input, chain or run record was identified in the approved archive or seven public trees. This does not address private author files. |
| T-004 | Trace one named paper geometry with the analyst. | Historical link open; provenance limits recorded | `I116-FX-G2-FRST105`, Sec. V.B.2, Eqs. V.8–V.12. Historical attribution, crosswalk, search coverage, and data remain unknown or uncertified; the witness point order remains explicit and cannot be promoted to historical provenance. |
| T-005 | Draft and validate the versioned interchange schema. | Schema and validator controls are defined; validation evidence is external. | The validator enforces a closed source-role enum and an empty schema registry, codes schema-evaluation failures, and checks deep nesting, remote references, and wrong-typed fields. |
| T-006 | Draft the fixture manifest with explicit unsupported fields. | Fixture and claims table preserve the source limits. | Preserve the exact archive identity, identity-free no-code record, fixed-geometry counting, unsupported posterior values, witness point order, and unresolved normalization. State that Geometry 2 is one of two geometries with seven host runs each (14 total) for the 6 µeV analysis; retain the 20 neV coverage limits. Thirty walkers follows the paper's `10 × h^{1,1}` rule for `h^{1,1}=3`, not a printed Geometry 2 count. |
| T-007 | Reconcile normalization and other source conflicts. | Unresolved choices recorded | The II.4/A.3/A.6/C.18 conflict remains open; no physical axion normalization or common ensemble weights are adopted. |
| T-008 | Freeze exact artifact identities and commission independent review. | Exact identities and independent verdicts are recorded externally. | Reviewers inspect the exact artifact hashes and issue a verdict; the coordinator owns integration. |
| T-009 | Obtain Owner decision on the revised exact identities. | Source contract v1 accepted at `7919171` under T-009 decision A; acceptance remains bound to those exact identities. | Later sets require independent review and a separate Owner decision. |
| T-011 | Close the 2026-12-04 scientific author-review findings. | Provenance limits remain. | Keep source attribution, likelihoods, chart density, figure limits, and unit semantics evidence-bound. The exact paper-v1 code revision and data snapshot remain unidentified. |
| T-012 | Freeze every epistemic claim in the named fixture. | Claim inventory and values are governed by the canonical claims table. | The claims table binds every path, container type and scalar value. Validator controls cover selector integrity, traceback prevention, role enum, and schema references without changing scientific conclusions. |

## Review boundary

The earlier Owner-accepted milestone SHA-256 is
`ad85e9807b27153049bd5618a3af62d1cd52e341cbafdd6a705a0ec45682f80c`; the
remaining-source addendum acceptance applies to the accepted bytes
`efad51c943bcec6246d464f1b672ea025f66740a6e955997c384bae916b5e2fc`. The
current addendum file is
`13c88b4dbe97aa8e8eb9f2d72070add3561cc0df2a9c8ce6ee2d32d9f3a287ea`; it differs
only in the status line and one link path. The Owner accepted source contract
v1 at commit `7919171` under T-009 decision A. That acceptance remains bound to
its exact identities and does not transfer to revised bytes. The paper-derived
fixed-geometry fixture makes no historical FRST105 replay claim. The
finite-ensemble record remains separately hash-bound and incomplete.

The review-01 seven-file set was not kept. Its recorded prefixes are:
`spec.md` `da42d819`, `fixture-manifest-v1.json` `69c3a468`,
`validate_fixture_manifest.py` `81171260`, `interchange-v1.schema.json`
`b0536207`, `source-manifest-v1.json` `733cec37`, `plan.md` `e8980fea`, and
`tasks.md` `c8cd37e3`. The prior identities and Owner acceptance remain
historical and exact. Each revised set requires fresh independent review of
the schema and exact artifact identities before a later Owner decision.
