# #116 remaining source contract

Owner accepted the independently reviewed source addendum on 2026-11-20. The accepted Geometry 2 paper fixture is the first milestone. This addendum defines what can be recovered about the other fixed geometries, the finite samples and the flows. The Geometry 2 posterior specification proceeds independently.

The source is arXiv:2512.00144v1, archive SHA-256 `e80d5707bd1da06d1312d44e0362941b66f9c8cc88d4a06962fbb7b1ef93a43b`. Locators below refer to that archive's main_PRD.tex and figures. The comparison-only companion revision is `6df14e43b51c243784c6516e5dc0a22add28dc93`. Source history and the missing historical snapshot are documented in [the source manifest](source-manifest-v1.json).

## Other fixed geometries

| Source case | What identifies it in v1 | Gate for stronger claims |
|---|---|---|
| Geometry 1, FRST44, V.B.1, Figs. 15–16 | V.4 point columns, V.5 ordered charges, V.6 facets, V.7 divisor expressions. Each host choice conditions a separate run. D5 and D7 are highlighted. | Bind triangulation and ordered basis, validate the divisor-volume polynomial, and bind historical outputs before a historical replay claim. |
| Section IV example, Fig. 9 | IV.1 vertices, simplicial cone and D1/D4/D5/D7 labels | Identify the triangulation and crosswalk before comparing a generated geometry. |
| h11=9, Figs. 3–4 | Figure stem ex_8, 28 generators | Require a polytope and triangulation witness before asserting an exact timing replay. |
| h11=3 flow comparison, III.B and Fig. 5 | Four-generator non-simplicial cone | Resolve point set, triangulation, actual chart and flow input dimension. |
| h11=30 GA example, Sec. IV and Fig. 11 | Selected simplicial-cone example | Bind the selected geometry. Selection does not support a typicality claim. |
| h11=7 cosmology example, V.C and Figs. 1,19 | Reference to Sheridan et al., Sec. 4.2.3, and the stated cosmological likelihoods | Recover geometry, conventions, priors, observational inputs and run bindings. Its CMB and Lyman-alpha likelihoods belong to this case. |

Geometry 1 has a checkable source conflict. At t=(4,1,2), V.6 gives Ht=(1,1,1). At 2t it gives (2,2,2). V.7 as printed gives τ5=17/2 and 33, although a degree-two volume requires 34 at 2t. The printed τ7 scales from 1 to 4. The linear t₂ term is at main_PRD.tex:746. Substituting t₂² restores homogeneity and is a candidate correction. Adoption needs independent evidence or explicit scientific-owner direction. This conflict is local to Geometry 1.

## Finite ensembles

Preserve a separate membership table per analysis with polytope ID, point ordering, FRST or equivalence key, CY identity when evidenced, inclusion reason, number of retained moduli points, divisor or axion index, and aggregation weight. Unknown entries remain explicit. Record selection levels separately so that uniform polytope selection is distinguishable from uniform weights over geometries, moduli points or axions.

| Analysis | Published selection and unit | Evidence missing for replay |
|---|---|---|
| III.A.1 timing, random comparison subsets | 100 uniformly chosen KS polytopes per studied h11≤11 and one geometry drawn per selected polytope | IDs, selection seeds, triangulations and retained chains |
| IV, especially Fig. 6 | Caption describes exhaustive geometry marginalization for h11=3,4 and random selected geometries elsewhere. Observable includes prime toric divisors and moduli samples. | Per-class and per-divisor membership, sample counts and pooling weights |
| V.A mass–decay distribution | h11=3 FRST classes after partial degeneracy removal, with axions from sampled points. Supplementary results are described for h11=4,5. | Class definition sufficient for replay, retained identities, chain and axion membership, weights and supplementary numerical data |
| Abstract, introduction and conclusions | Exhaustiveness ranges differ across passages. The introduction footnote explicitly acknowledges remaining CY degeneracy. | Reconcile analysis-specific ranges against member lists before assigning any completeness label. |

A quoted aggregate or figure match is insufficient to establish equal populations. A population comparison requires matching identities at the counting level, per-analysis cuts and weights. Historical evidence may instead be recorded as unavailable with a precise source locator.

## Normalizing-flow domains

1. **III.B / Appendix B, geometry-space flow.** Section III.B calls the training domain the “original Kähler cone” (line 419). For the toric hypersurfaces studied here the authors explicitly use K_union ⊆ K_X throughout (line 294). Training uses generator log-coordinates on unstretched K_union and reverse KL with radial penalty R=15 and weight 1. Generated points are then retained inside the DSKC with V_tip ≤ V ≤ 10¹⁰ V_tip. Record the training, generated and retained distributions separately.

   The source gives one log-coordinate per generator (lines 235, 241–245) and four generators for its three-modulus comparison (lines 434–439). Its reported parameter count (line 432) creates an architecture/dimension conflict under the full-vector implementation. With biases and separate full-vector scale and translation networks, the count for 16 layers is 32[(D+1)256 + 3(256+1)256 + (256+1)D]. This yields 6,373,472 for D=3 (the printed total) and 6,389,888 for D=4 (the stated generator dimension). Networks operating on masked subvectors use different input/output widths and need a separate count. The historical dimension, masking implementation, comparison-chain chart, weights and checkpoint remain unresolved pending source code or a bound training artifact. The accepted non-simplicial fiber-volume condition applies to any proposed identification of the generator pushforward with WP.
2. **V.A / Appendix B, axion-observable flow.** Forward-KL training fits the h11=3 finite-ensemble MCMC distribution in two mass/decay observables before a QCD likelihood. The paper reports eight affine layers, 1,000 epochs and batch 512. Record data coordinates and transforms, axion sampling weights, training/evaluation split and checkpoint identity when evidenced. Preserve the text/figure distinction (50,000 generated versus 10,000 in Fig. 14) without assuming which samples were plotted or retained.

For each flow require a pinned data or target identity, training support and loss, output transformation, postselection, model and validation artifacts before claiming historical model reproduction. A future reconstruction can be labeled as such with explicit assumptions. Draft source records and figure descriptions alone support neither recovered weights nor a quantitative agreement threshold.

## Geometry 2 reconstruction evidence after milestone acceptance

The first search on the Eq. V.8 polytope produced a fine, regular, star triangulation with h11=3 and canonical simplex key `99c4effcb2c8acb2a377826720e800abaa0c9a2782801d45e3e51544e458ed84`. In CYTools 1.4.12 the ordered P1–P7 charge columns match Eq. V.9 with identity basis map. The cubic and derived D2 and D6 divisor volumes match V.10–11. Of eight raw Mori-cap inequalities, three are the printed V.12 extreme rows and the other five are redundant. Both cone inclusions were checked exactly. The results record containing simplices, heights and transforms has SHA-256 `2b79b9b9fa65713e5139d5abc1c51602de05f330ed3ed673c28290a624d03d45`.

This supplies a concrete fixture for testing the printed geometry. Two 501-proposal passes used the same seed and recovered one distinct counted key. Additional exploratory calls had incomplete accounting, including an eager enumeration of unrecorded length. Total coverage against the 100-distinct cap is uncertified, and the verification replay started 19 seconds after the nominal deadline. Uniqueness and attribution to the authors' historical run remain open.
