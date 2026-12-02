if !isdefined(@__MODULE__, :Cyax252Step3Runtime)
    include("runtime_env.jl")
end
const CYAX252_STEP3_RUNTIME_ENVIRONMENT =
    Cyax252Step3Runtime.prepare_validation_environment!()

if !isdefined(@__MODULE__, :Cyax252WProgram)
    include(joinpath(@__DIR__, "..", "cyax252_step2a", "w_program.jl"))
end

module Cyax252Step3

using Nemo
using Libdl
using SHA
using TOML
using LinearAlgebra
using Zlib_jll
using ..Cyax252WProgram

const WP = Cyax252WProgram

include("core.jl")
include("json.jl")
include("npz.jl")
include("kernel.jl")
include("superrad.jl")

export Step3Error, TensorNode, GridSpec, FrozenNodeList, KernelJob,
       KernelObservation, NodeBuildResult, PairCheck, RTable,
       KERNEL_JOBS, FROZEN_ALPHA_AXIS, FROZEN_SPIN_AXIS, FROZEN_GRID,
       PAIR_THRESHOLD_ERRATUM_SHA256, PREREGISTERED_NODE_MASS_MSUN,
       pair_threshold_n_delta, pair_threshold_eV,
       load_frozen_nodes, load_w_binding, synthetic_node_list, validate_node_list,
       load_frozen_nodes_json, MuKey, FrozenMuKeyList, load_mu_keys_json, mu_key_for,
       FrozenWBindingIndex, load_w_bindings_json, w_binding_for,
       production_w_lookup, rate_input_from_mu_key,
       bilinear_weights, interpolate_r, build_r_table, canonical_table_bytes,
       verify_table, RateInput, WBinding, RateResult, SuperRadPoint, production_rate,
       RowEvidence, Tally, classify_row, tally_rows,
       solve_kernel_job, evaluate_fraction, backward_fraction, forward_fraction,
       kernel_observation, production_kernel_job, build_production_r_table,
       parse_canonical_acb,
       KernelInput, KernelFailure, safeguarded_newton, SuperRadFits, SuperRadFitData,
       SuperRadGridData, load_superrad_fits, load_superrad_grid,
       SuperRadNPYMetadata, SuperRadNPZArchive, read_superrad_npz,
       preflight_superrad_npz, preflight_superrad_archives,
       SuperRadTriangulation, SuperRadTriangulationSet,
       SuperRadReferenceInventory, verify_superrad_reference_inventory,
       superrad_triangulation_inventory,
       encode_superrad_triangulation, parse_superrad_triangulation,
       read_superrad_triangulation_asset, load_superrad_triangulation,
       bind_superrad_triangulation,
       bind_superrad_triangulation_set, verify_superrad_triangulation,
       verify_superrad_ordinate_binding, verify_superrad_ordinate_identity,
       verify_superrad_ordinate_values,
       verify_superrad_triangulation_set,
       interpolate_superrad_triangulation, interpolate_superrad_grid,
       superrad_y, fit_real, fit_imaginary, superrad_grid_point,
       superrad_validation_coordinates, verify_superrad_validation_manifest,
       superrad_validation_manifest, compare_superrad_batch, compare_superrad_manifest,
       load_superrad_collision_lists, parse_superrad_public_sample_spins,
       verify_superrad_collision_guard, verify_superrad_preentry_guard_record,
       run_superrad_pycall_triangulation_validation

end # module Cyax252Step3
