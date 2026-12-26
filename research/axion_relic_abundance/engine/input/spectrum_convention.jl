# Kinetic normalization of CYAxiverse physical spectra (CYAX-0232), read as a label. Stored masses and decay constants already contain
# their normalization: nothing in this module multiplies or divides them by it. Same acceptance rule as CYAxiverse.read.f1_label,
# stated here because the analysis environment does not load CYAxiverse. Python counterpart: engine/relic/common.py.

const CURRENT_CONVENTION = "sugra_c1"          # K_real = 2 inv(Kinv); label required
const LEGACY_CONVENTION = "legacy_c_half"      # K_real = inv(Kinv); unlabelled, inferred from the schema
const CURRENT_SCHEMA, LEGACY_SCHEMA = "cyaxiverse-physical-spectrum-4", "cyaxiverse-physical-spectrum-3"

"""(kinetic_normalization, inferred) of a schema version and its label (`nothing` if absent); an error for every other pair."""
function spectrum_convention(schema, label)
    schema == CURRENT_SCHEMA && label == CURRENT_CONVENTION && return (CURRENT_CONVENTION, false)
    schema == LEGACY_SCHEMA && label === nothing && return (LEGACY_CONVENTION, true)
    error("unsupported schema_version $(repr(schema)) with kinetic_normalization $(repr(label)); accepted: " *
          "$CURRENT_SCHEMA labelled $CURRENT_CONVENTION, or unlabelled $LEGACY_SCHEMA ($LEGACY_CONVENTION)")
end

"""Convention of an open HDF5 spectrum file."""
function stored_convention(file)
    metadata(k) = (p = "spectrum/physical/metadata/$k"; haskey(file, p) ? read(file[p]) : nothing)
    return spectrum_convention(metadata("schema_version"), metadata("kinetic_normalization"))
end

"""Convention of a run configuration (section `input`). A configuration without label predates CYAX-0232 and is read by its schema."""
function run_convention(input)
    schema = input["spectrum_settings"]["schema_version"]
    label, inferred = get(input, "kinetic_normalization", nothing), get(input, "kinetic_normalization_inferred", nothing)
    found = spectrum_convention(schema, schema == LEGACY_SCHEMA && label == LEGACY_CONVENTION ? nothing : label)
    label === inferred === nothing || (label, inferred) == found ||
        error("run configuration: kinetic_normalization $(repr(label)) (inferred: $(repr(inferred))) contradicts schema_version $(repr(schema))")
    return found
end

"""Convention in which a CYAxiverse checkout computes. Revisions before CYAX-0232 define no constant and use inv(Kinv)."""
function package_convention(package::Module)
    label = isdefined(package, :KINETIC_NORMALIZATION) ? String(getfield(package, :KINETIC_NORMALIZATION)) : LEGACY_CONVENTION
    label in (CURRENT_CONVENTION, LEGACY_CONVENTION) || error("CYAxiverse checkout with unknown KINETIC_NORMALIZATION $label")
    return label
end

"""Convention of the open spectrum file; an error unless the CYAxiverse checkout computes in the same one."""
function require_same_convention(file, package::Module)
    stored, _ = stored_convention(file)
    computed = package_convention(package)
    stored == computed || error("kinetic normalization mismatch: stored spectrum $stored, CYAxiverse checkout $computed")
    return stored
end
