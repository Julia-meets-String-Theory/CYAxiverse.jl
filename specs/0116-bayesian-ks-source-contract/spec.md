# CYAX-0116 Bayesian Kähler–Saxion source contract

**Status:** Acceptance state and the bound identities of each frozen set are recorded outside this file, in the freeze manifest and the Owner acceptance record; the Owner-accepted set is `7919171` until a later set is accepted.

**Class:** S2, scientific source contract  
**Governing issue:** [CYAX #116](https://github.com/Julia-meets-String-Theory/CYAxiverse.jl/issues/116)  
**Package/API impact:** none; source and contract artifacts only

## Purpose

Reconstruct a replayable source contract for the fixed geometries and finite
ensemble reported in arXiv:2512.00144v1. Record the paper, companion code, and
data identities separately. Define an interchange format and a named fixture
only when each value has an evidence-backed source. Preserve missing identities
and unresolved conventions as explicit gaps.

This contract cannot establish a universal prior over the full
Kreuzer–Skarke population. It does not authorize sampler implementation or
execution; those belong to CYAX #120 and require the separate Owner grant.

## Evidence and current source status

| Kind | Finding | Evidence |
|---|---|---|
| Owner-approved source fact | The paper input is `arXiv-2512.00144v1.tar.gz`, SHA-256 `e80d5707bd1da06d1312d44e0362941b66f9c8cc88d4a06962fbb7b1ef93a43b`. | [Owner approval on #116](https://github.com/Julia-meets-String-Theory/CYAxiverse.jl/issues/116#issuecomment-5556548484); the local archive was hashed and matched. |
| Paper source fact | arXiv lists v1 as submitted 2025-11-28 19:00 UTC. The paper points to the companion repository but does not pin a commit. | [arXiv version history](https://arxiv.org/abs/2512.00144); `main_PRD.tex` in the approved archive, line 539. |
| Companion history fact | The last public main commit before v1 submission is `7df40f2d5093e40fee530eee309b26a217002265` (2025-11-28 16:56:47 UTC); its tree contains no code or data. | [Commit](https://github.com/AndreasSchachner/kahler_cone_sampler/commit/7df40f2d5093e40fee530eee309b26a217002265). |
| Companion history fact | The first tracked code modules appear in `6df14e43b51c243784c6516e5dc0a22add28dc93` (2025-12-02 10:28:17 UTC). The later `64b9d363048806ed575db7f3d261f369e1ef7afa` (2025-12-05 12:13:16 UTC) adds `notebooks/mcmc.ipynb`. | [Code commit](https://github.com/AndreasSchachner/kahler_cone_sampler/commit/6df14e43b51c243784c6516e5dc0a22add28dc93); [notebook commit](https://github.com/AndreasSchachner/kahler_cone_sampler/commit/64b9d363048806ed575db7f3d261f369e1ef7afa). |
| Owner provenance decision | The Owner confirms there is no paper-v1 code and directs use of `6df14e43b51c243784c6516e5dc0a22add28dc93` as the post-v1 code reference. This commit is not paper-v1 provenance. | Owner decision record `I116-OD-0049`; source manifest `owner_direction`. |
| Companion data fact | The public repository has only the `main` branch, no release, and no tracked `data/` directory in its seven-commit history. The README describes a `data` directory, but the recorded trees do not contain it. | [Repository](https://github.com/AndreasSchachner/kahler_cone_sampler); [README](https://github.com/AndreasSchachner/kahler_cone_sampler/blob/main/README.md); inspected commit trees. |
| Code-path fact, post-v1 only | The first public code accepts a `Polytope`, enumerates FRSTs with `poly.ntfe_frsts(N=2*N, triang_method='grow2d')`, and requests the Mori-cap and intersection numbers in CYTools `in_basis=True`, with GLSM charges returned by `glsm_charge_matrix(include_origin=False)`. It stores the polytope points and triangulation heights in caller-directed gzip-pickle outputs. | `code/mcmc_functions.py` and `code/util.py` at commit `6df14e4`; no FRST105 input or output file is tracked. |
| Geometry-link fact | No public source maps the paper's FRST105 label or height vector to a specific CYTools object, divisor ordering, or chain file. The later notebook uses a different example: the first fetched `h11=4` polytope and default triangulation. | [Paper-side candidate](https://arxiv.org/abs/2512.00144v1); [notebook commit](https://github.com/AndreasSchachner/kahler_cone_sampler/commit/64b9d363048806ed575db7f3d261f369e1ef7afa). |
| Post-v1 code convention fact | The first public code snapshot contains `Mpl_GeV = 2.4e18` in `axions.py` and a separate `2.435e18` conversion in `mcmc_functions.py`. Neither value is evidence of the paper-v1 execution input. | Code files at commit `6df14e4`; see also approved [CYAX-0232 specification](https://github.com/Julia-meets-String-Theory/CYAxiverse.jl/blob/f0975362126b4e7af2882fdd3d15dbfcd0651604/specs/0232-kinetic-normalization/spec.md#L85). |
| Paper archive fact | The approved tar contains the TeX source, bibliography, and figures; it does not contain companion code or raw analysis data. | Archive listing verified against the approved SHA. |
| Inference, limited to public evidence | Neither an exact companion code revision nor the data snapshot used for paper v1 can be identified from the cited public sources. Commit `6df14e4` is the first public code snapshot, but it postdates v1 and is not evidence of the v1 execution snapshot. | Inference from the paper timestamp, commit history, and tracked trees above. |

The Owner confirms that no paper-v1 code exists. The first public code commit,
`6df14e43b51c243784c6516e5dc0a22add28dc93`, is the Owner-directed comparison
reference only. Do not label it as the paper-v1 implementation or treat it as
evidence for the historical execution.

## Normative requirements

### R-001 Source identity

The manifest MUST bind the paper version and approved archive digest. It MUST
record the companion repository and an exact code revision only when that
revision is supported by evidence connecting it to the paper-v1 results. It
MUST record each data artifact by durable identity and digest. An absent or
unavailable identity MUST be represented as missing or unresolved, with the
evidence searched and the limitation stated. A branch name or current HEAD is
not an exact revision. The last pre-v1 public tree, the Owner-directed first
post-v1 comparison revision, and the missing historical data identity MUST be
separate records. A dated, complete-tree revalidation may support the public
history search, but cannot establish whether private author files existed.
The claims table checked by N11 is the primary guard for exact locator text;
the validator's locator blocklist is secondary.
While the bound source manifest records no paper-v1 code, the freeze validator
MUST reject every `exact_historical_run_code` status and any paper-v1 code role
attached to a non-null revision, regardless of revision identity or whether a
historical replay is claimed. For this rule, a normalized role is a paper-v1
code role when it contains a `paper` or `papers` token, a `v1` token or the `version` and `1`
tokens, and at least one of `code`, `implementation`, `source`, or `software`.
The interchange schema MUST restrict `source_revisions[].role` to its closed
enum of the four roles in use by this fixture.
`exact_paper_v1` MUST identify only the bound
paper archive record: its `paper_v1` role, arXiv v1 URI, `v1` revision, and
artifact digest MUST match the approved archive. No Git revision may use this
status. The companion-code absence record MUST omit `revision`, `tree_sha`, and
`artifact_sha256`; the interchange schema MUST forbid these identity fields on
that record.

### R-002 Geometry hierarchy and membership

Each fixture MUST preserve the hierarchy polytope → triangulation → CY
geometry → Kähler-moduli point. It MUST state the identity and evidence for
each level, the selection route, membership filters, and counting unit. Fixed
geometries and finite ensembles MUST remain separately labelled. A selected
finite ensemble MUST NOT be described as the complete Kreuzer–Skarke
population. A reconstructed equation-compatible witness MUST be separate from
the historical triangulation identity; its key, ordered columns, and basis map
MUST NOT fill unknown historical heights, key, code mapping, chain, or data
identities. The witness MUST also bind its generator and result record by
relative locators and SHA-256 values under an opaque evidence reference.
That reference is reconstruction evidence only; it MUST NOT fill the historical
data identity. The reference names project-held evidence that is not distributed
with this contract or the paper archive. The G2 fixture is one selected fixed
geometry. Any finite-ensemble description MUST link to its separate hash-bound
source record.

The freeze validator MUST reject witness heights, attribution, or a basis
crosswalk promoted to historical FRST105 identity while the bound source
manifest records no paper-v1 code or data. The eight reconstructed heights MUST
state their point order explicitly.

### R-003 Measure and coordinate conventions

The contract MUST record the Weil–Petersson measure, coordinates, density,
Jacobian, normalization, basis and units, cone, tip definition, and volume
cuts, with source locators and evidence status. `K_∪`, SKC, and DSKC MUST be
represented as distinct choices. Missing source details MUST remain unknown;
they MUST NOT be filled by inference without Owner approval.

For the G2 hyperplane chart, the fixture MUST bind the ordered Eq. V.12 matrix
`H`, `theta_bar = log(H t)`, `det(H)`, and the complete Eq. III.2 log density
`(1/2) log|det M| + sum(log(H t)) - log|det H|`. It MUST distinguish
`tau_basis = grad V` used by the metric from the seven prime-divisor volumes
`Q^T grad V`. It MUST record geometric volumes in string units and store a
basis/convention label separately from physical units. A full coordinate
change preserves the law on `t`; a change in the selected independent
hyperplane rows can change the chart log density by a point-dependent term.
Each Jacobian record MUST state which derivative appears in its factor. For
the listed forward map `t -> theta_bar`, the density multiplier is
`abs(det(dt/dtheta_bar)) = product_i((H t)_i) / abs(det(H))`; it is the
inverse of the forward determinant `det(dtheta_bar/dt)`.

Jacobian fields MUST be typed and nonblank, and the frozen G2 chart MUST retain
the complete Eq. III.2 density and printed `det(H)`. Geometric volumes MUST use
the controlled `string units` value. A normalization marked `source_conflict`
cannot carry an adopted convention; a resolved or adopted convention requires
a hash-bound Owner-decision reference.

For a non-simplicial cone, record Eq. III.1 as the paper’s stated generator-coordinate prescription, noting that its rectangular determinant is undefined. If that factor is treated as a positive constant, the prescription pushes forward to WP density multiplied by the positive-generator fiber volume. It agrees with normalized WP only when this factor is constant almost everywhere on the retained physical region, or when an explicit fiber correction is supplied, with finite nonzero normalizers. Physical-coordinate cuts alone do not generally remove the factor.

For the Sec. V axion volume cut, Eq. (V.1) reports both its symbolic formula and
the rounded approximation `6.2 × 10^12`. Preserve the number as a
paper-reported approximation. The historical numeric Planck-mass input remains
unspecified, and this cut does not apply to the analytic fixture points.

### R-004 Sampling domains

The `emcee` and Real-NVP domains, parameterizations, data inputs, and
diagnostics MUST be recorded separately. A shared geometry does not establish
a shared sampling domain or measure implementation. For the axion analyses,
record the source-defined hyperplane MCMC route, walker count, initialization,
volume cap, and stopping rule in the Sec. V geometry record when the paper
states them. Keep the Sec. V.A nearest-to-40 divisor likelihood in Eq. (V.2)
separate from the fixed-host likelihood in Eq. (V.3). The latter combines the
divisor-volume Gaussian (center 40, width 5 string units) with a Gaussian in
the base-10 mass ratio (center 6 micro-eV, width 0.5). These are reported
likelihood parameters, not recovered posterior values. Sec. V.B reports seven
MCMC runs for Geometry 2, one for each QCD host, within the 6 µeV analysis
reported in main_PRD.tex lines 697–700. The paper reports seven host runs for
each of two geometries; Geometry 2 is one of them (14 in total). main_PRD.tex
line 833 reports a 20 neV DMRadio subset without a run count, geometry or host
coverage, or sample-reuse status. The paper's `10 × h^{1,1}` walker rule implies
30 walkers at `h^{1,1}=3`; 30 is derived from that rule, not printed as a
Geometry 2-specific value. The seven 6 µeV host runs do not define a finite
geometry ensemble. Both likelihood records and their typed source parameters
are required by the fixture contract.

### R-005 Interchange schema

The proposed interchange schema MUST be versioned independently of the Julia
package version. It MUST represent source identities, geometry hierarchy,
membership, basis conventions, units, measure and cone choices, sampling
method, and supported observables. For each observable it MUST distinguish a
paper-reported target, a value present in identified data, a reproduced value,
and an unavailable or unsupported target.

A reproduced value uses evidence_status `reproduced` and records a reproduction kind and a nonblank evidence locator. Use `analytic_replay` for a documented equation-level replay and `historical_run_replay` for a replay bound to the historical inputs and run. Formula-derived fixture targets retain their own evidence status.

The schema or its documented freeze validator MUST reject a claim scope that
conflicts with its membership counting unit, a finite-ensemble relabelling of
the one-geometry G2 fixture, a non-null value for any unsupported paper target
under any evidence status, and a historical replay without identified code, data,
input, and run-record digests. The historical code binding MUST identify an
exact historical-run code revision; a post-v1 comparison candidate is not
sufficient. Input and run-record digests MUST each match a distinct present
artifact with the corresponding historical role, and replay data MUST bind a
present historical chain or analysis-data artifact. Every local contract
reference MUST resolve inside the fixture directory and match its digest. A
locator string or a source manifest alone is not historical-run evidence. The
claims table checked by N11 is the primary guard for exact locator text; the
validator's locator blocklist is secondary. A
plot locator cannot establish any replay kind. This includes a `fig` or
`figure` locator and a TeX `\ref{fig...}` locator. A fixture marked `owner_accepted`
or a resolved normalization MUST carry a matching, hash-bound Owner decision.
The binding MUST identify a decision in the allowlist in the digest-bound
`source-manifest-v1` record and MUST use that contract reference ID. The listed
decision's authorized action scope MUST match the requested normalization or
fixture-acceptance action. Mutable `status` or `purpose` labels on another
contract reference, including a draft specification, MUST NOT establish a
decision. The current allowlist covers primary archive identity and companion
code/data provenance only; it does not authorize fixture acceptance or a
normalization choice.
V.2 and V.3 definitions and typed parameters are required; unit fields use the
controlled vocabulary. Missing `jsonschema` MUST fail validation rather than
skip Draft 2020-12 checks.
Jacobian entries MUST carry their route, source locator, nonempty
coordinate/factor fields, and factor derivative direction. Every chart MUST
contain its required content or an explicit unknown status. Valid analytic
reconstructions MUST remain representable when historical identities are
missing. The G2 fixture is fixed-geometry-only; the hash-bound finite-ensemble
source record is separate.

### R-006 Named acceptance fixture

The first milestone uses Geometry 2 in the printed basis of Eqs. V.8–V.12.
Keep the paper's historical FRST105 label, unknown height vector/key and
unknown companion crosswalk distinct from the equation-compatible CYTools
1.4.12 witness, its canonical simplex key, result digest, identity basis map,
and ordered P1–P7 columns. Record that witness as a bounded reconstruction
with uncertified search coverage and no historical attribution. Use the CY
volume, all seven prime toric divisor volumes, the three printed facet
inequalities, and fixed-geometry density checks. Full SKC/DSKC membership
remains conditional on the full curve lattice and the II.15/II.16 basis-row
boundary. Report which fixture points touch the printed Ht=1 boundary.

Dimensionful axion masses and decay constants remain unsupported while the
II.4/A.3/A.6/C.18 normalization conflict is unresolved. Fig. 17 shows corner
plots for D2 and D6. For the 6 µeV analysis, Fig. 18 compares all seven host
choices and omits D1 because its log-probability values are too small to
display; neither figure supplies numeric posterior targets. The Sec. V Eq. V.1 volume cut applies to
the historical sampling analysis as described, not to the four analytic
equation-check points. Keep it separate from the Sec. III.A.1 timing cut and
minimum-norm SKC tip.
The four listed points are analytic inputs. Reproduce exact rational values
for V, the seven components of Qᵀ∇V, the three components of Ht, and det M
from II.5. Test Ht > 0 for the cone interior and report Ht ≥ 1 for the
printed stretching rows separately. For the three points on the same ray,
det M multiplied by the square of the product of the components of Ht
must be constant (|det H| = 1). This tests the log-coordinate density
without assigning an absolute normalization. The fourth point checks a
different direction. Rigorous historical-run reproduction remains open.

### R-007 Acceptance and review

The frozen identity set comprises `spec.md`, `plan.md`, `tasks.md`,
`source-manifest-v1.json`, `fixture-claims-v1.json`, `fixture-manifest-v1.json`,
`interchange-v1.schema.json`, and `validate_fixture_manifest.py`. The freeze
manifest MUST record the SHA-256 of `spec.md` plus each of the other seven
files, and the complete self-test output. The gate rests on the full-file
`spec.md` SHA-256 plus these exact identities. The review MUST be fresh-context,
independent of the authors, and bound to every listed identity. `draft`,
`provisional`, `reviewed`, and `Owner accepted` MUST stay distinct states.
The Owner accepted source contract v1 under T-009 at commit `7919171`; that
acceptance remains bound to its exact identities and does not transfer to
revised bytes. Artifact existence or a partial review PASS does not imply
scientific acceptance.

### R-008 Frozen fixture claims

The named draft fixture is a fixed claim record. Its canonical claims MUST be
stored in `fixture-claims-v1.json`. The canonical table inventories and freezes
all 899 RFC 6901 JSON paths: the type of every container in `container_types`
and the exact value of every scalar path in `claims`. The named fixture has no
numeric observable value allowlist; all 16 source-supported observable records
are frozen exactly. A future exception MUST be an explicit numeric
observable value path checked by the fixture's equation rules and independently
reviewed. Any added, removed, redirected, reordered, or changed path outside
that reviewed allowlist MUST reject. This binds every contract-reference field
(including IDs, paths, digests, purposes, statuses, and sections), every Owner
binding, and every addendum field. Duplicate JSON object keys, non-finite
constants, a UTF-8 BOM, or any JSON decoding or parse error MUST produce a
coded FAIL with exit status 1; the parser MUST reject duplicate keys in every
object, NaN, Infinity, -Infinity, and decimal values that parse to a non-finite
number. A bound source-manifest parse failure MUST also produce N12. A valid
JSON document that is not a valid JSON Schema MUST produce coded N10 with exit
status 1. The validator MUST pass an empty JSON Schema reference registry so
that schema references are never fetched. Schema-evaluation failures MUST
produce coded N10 with exit status 1. Recursion during schema evaluation MUST
produce coded N12 with exit status 1 and no traceback. Any other unexpected
validation exception MUST produce coded N12 with exit status 1 and no traceback.

The `draft-spec-R003` reference uses `spec.md#R-003`; its fragment digest is
computed over the section located by the R-003 selector. The claims-table
digest is recorded below, and the full-file SHA-256 in the R-007 freeze manifest
is the integrity check for `spec.md`; the selector locates a fragment and
does not establish full-document Markdown integrity. The selector rejects
line separators other than LF, CR, or CRLF before splitting lines. A missing
or ambiguous section produces N9. Text inside a fence that the selector tracks
(top-level ``` or ~~~ lines indented at most three spaces) is not a section
heading; the selector does not interpret container blocks. All other contract
references bind complete file bytes.
The validator MUST reject a missing, malformed, reordered, or unbound table,
any path-inventory or container-type mismatch, any missing scalar claim, any
exact value mismatch, and any nonempty unapproved allowlist. Dictionary key
order is insignificant; array order and JSON value types are preserved.

The table's SHA-256 MUST be recorded here and checked against the table bytes
by the validator:

Canonical claims table: `fixture-claims-v1.json` (SHA-256: `22a2ba5c44f2bb8e2bab6adac619295a53268b1ef3125dffbde288eaff22d683`).

Changing a frozen value, adding a new path, or upgrading a status requires a
spec revision and claims-table digest update before independent review. The
fixture validator MUST NOT accept an analytic replay or other status promotion
that differs from the table. The self-test MUST include the three fresh N1/N3/N5
mutations from the review-03 analyst recheck as N11 controls and the three
round-4 analyst probes for redirected references, altered addendum scope, and
invented Owner bindings.

## Owner-approved intent and unresolved choices

The governing Issue and charter authorize reconstruction only for the paper's
selected fixed geometries and finite ensemble. They require the geometry
hierarchy, separate `K_∪`/SKC/DSKC treatment, and separate `emcee` and Real-NVP
domains. These are the current scope constraints.

The normalization record in approved CYAX-0232 identifies an internal
inconsistency in arXiv:2512.00144: Eq. C.18 implies `c = 1`, while Eqs. II.4
and A.3 define the kinetic metric without the matching factor and Eq. A.6
uses `cos(q phi)`. The convention MUST remain labelled as conflicting until
the Owner resolves how this paper is to be reproduced. This draft does not
choose a normalization.

## Population and sampling evidence

Sec. III.A.1 selects 100 polytopes uniformly per studied h11 ≤ 11 and draws one geometry per selected polytope for timing. Secs. IV and V separately describe finite FRST-class ensembles, with partial removal of CY degeneracy. Membership lists, seeds, retained counts and pooling weights are unresolved. The abstract and conclusions give different exhaustive ranges. Preserve the reported range for each analysis.

For emcee, distinguish generator log coefficients from logarithms of h11 independent facet coordinates. In the latter coordinates the WP density is proportional to sqrt(det M) times the product of the positive facet coordinates divided by |det Hbar|, with remaining inequalities imposed on the transformed point. K_union is the inner cone from the dual Mori-cap, SKC stretches curve volumes, and DSKC also requires all prime toric divisor volumes above one. Eqs. II.15 and II.16 differ on the selected curve rows. Full physical curve membership remains conditional. The paper defines the tip by minimum Euclidean norm subject to curve stretching. For timing it uses V_tip ≤ V ≤ 10¹⁰ V_tip. The comparison code sets the lower endpoint to 1. For Sec. V, Eq. V.1 prints a separate upper-limit formula and its rounded approximation 6.2×10¹²; treat this as a paper-reported approximation. The numerical Planck-mass input used by the historical runs remains unresolved.

Sec. III.A describes convergence at 75 slowest-parameter autocorrelation times. In Sec. III.B the first Real-NVP model trains on the generator prescription on K_union with radial regularization and subsequently filters to DSKC and the timing volume cut. Its reported comparison uses a visual diagnostic. Under biased full-vector scale and translation networks, the printed parameter count matches D=3 rather than the stated D=4 generator dimension. This inference depends on that architecture; masked-subvector networks use different input and output widths, so the historical dimension remains unverified. The second flow in Sec. V.A fits the finite h11=3 mass and decay-constant sample. Its weights and training data are unavailable.

## Review boundary

The exact v1 archive, pre-v1 tree, Owner-directed post-v1 comparison commit,
and absent historical data identity are bound separately in the source
manifest. The fixture includes four paper-derived points and a separately
identified equation-compatible witness. FRST105 remains the paper's label;
the historical heights/key, historical crosswalk, chain, and data remain
unavailable. This spec does not authorize a sampler or a historical-run claim.

## Version impact

The interchange schema version remains `1.0.0` and is unreleased. In
`source-manifest-v1.json`, `board_post` became `owner_decision_id` and
`owner_direction_board_record` became `owner_direction_decision_id`. In
`fixture-manifest-v1.json`, `fixture-claims-v1.json`, and
`interchange-v1.schema.json`, `private_evidence_ref` became
`evidence_reference`. `interchange-v1.schema.json` also closes the
`source_revisions[*].role` enum to the four supported roles. These are draft
changes; no schema release or consumer compatibility promise was made. This
draft label does not claim compatibility with earlier draft bytes. Freeze and
review the schema before its first release. The Julia package version, public
APIs, scientific behavior, and persisted scientific schemas do not change.
