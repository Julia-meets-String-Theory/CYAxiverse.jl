struct SuperRadFits
    amat1::Matrix{Float64}
    bmat1::Matrix{Float64}
    cmat1::Matrix{Float64}
    function SuperRadFits(amat1, bmat1, cmat1)
        size(amat1) == (3, 4) || throw(DimensionMismatch("amat1 must be 3×4"))
        size(bmat1) == (4, 3) || throw(DimensionMismatch("bmat1 must be 4×3"))
        size(cmat1) == (4, 3) || throw(DimensionMismatch("cmat1 must be 4×3"))
        arrays = (Matrix{Float64}(amat1), Matrix{Float64}(bmat1), Matrix{Float64}(cmat1))
        all(A -> all(isfinite, A), arrays) ||
            throw(ArgumentError("fit coefficients must be finite Float64 values"))
        new(arrays...)
    end
end

const SUPERRAD_RELATIVE_TOLERANCE = 32 * eps(Float64)
const SUPERRAD_GRID_SHA256 = "0af6efcad96790c03d432033c77e7d6817d1ef34dda7aaf0b2a9612a4c8ccd39"
const SUPERRAD_FITS_SHA256 = "ec64b6fbdeb13abee2dff73833dc06bfea8a6338b37d51aa02f1cef325917fbf"
const SUPERRAD_SOURCE_SHA256 = "72804b94fcf0b5419977e04d3b19e19393f3806c52741a22553e7db4722ccdd9"
const SUPERRAD_WHEEL_SHA256 = "be93cc8d31d9784741e7a8857ddca456d9b09c715ed14a52f4877fb5268be962"
const SUPERRAD_PACKAGE_MANIFEST_SHA256 = "005f084eb07858fc45f27066c0d0ee4b3e42744fc4d50fdc38b8d6bcdcb7de52"
const SUPERRAD_RESOURCE_MANIFEST_SHA256 = "7d79302367a0bd0d40def46414da1b3872533746a327feb6620cfaee17d35981"
const SUPERRAD_M2_RESOURCE_SHA256 = "bae7b0085588b1e3301c3d4a9bbd10963ffb986b56a7d94ee0454d264d8191c6"
const SUPERRAD_FREQSHIFT_RESOURCE_SHA256 = "d9bf8934546c4cf33f18574e6554f1e4e0bc08085f12de5b1ce93e3553dd9c26"
const SUPERRAD_SATURATION_RESOURCE_SHA256 = "93e86d4cca36dc451f4947c3a13f9ade7439858578220589c79586dec072d2e2"
const SUPERRAD_SCIPY_VERSION = "1.18.0"
const SUPERRAD_SCIPY_SOURCE_RECEIPT_SHA256 =
    "db644d36380ae3ccbf53ac4aa7708d08e4d4d52c4766a009ca32694948a88bd4"
const SUPERRAD_SCIPY_SDIST_SHA256 =
    "67b2ad2ad54c72ca6d04975a9b2df8c3638c34ddd5b28738e94fc2b57929d378"
const SUPERRAD_SCIPY_INTERPND_SHA256 =
    "7db9df321a186c0230039fd535297cc2c11b32a14461a1db213b0262eb682bc5"
const SUPERRAD_SCIPY_QHULL_SOURCE_SHA256 =
    "61690c3333cfbac03714446c6c5d58e6fa895e5c9f8d251b8c9d2cee653e6c7a"
const SUPERRAD_PUBLIC_SAMPLE_SHA256 = "d2e2f88abcdbd6a545f4c20d071df844b253fefbadcd20bd601734bacbdf1318"
const SUPERRAD_PUBLIC_SAMPLE_ROW_COUNT = 1838
const SUPERRAD_FROZEN_REFERENCE_COUNT = 177
const SUPERRAD_NAMED_EXCLUSION_COUNT = 7

function _superrad_libm_candidates()
    Sys.isapple() && return ("/usr/lib/libSystem.B.dylib",)
    if Sys.islinux()
        discovered = Libdl.find_library(["libm.so.6", "m", "libm"])
        return isempty(discovered) ? ("libm.so.6", "libm") :
                                    (discovered, "libm.so.6", "libm")
    elseif Sys.iswindows()
        discovered = Libdl.find_library(["ucrtbase", "msvcrt"])
        return isempty(discovered) ? ("ucrtbase.dll", "msvcrt.dll") :
                                    (discovered, "ucrtbase.dll", "msvcrt.dll")
    end
    discovered = Libdl.find_library(["m", "libm"])
    return isempty(discovered) ? ("libm",) : (discovered, "libm")
end

function _superrad_resolve_libm_pow()
    for path in unique(_superrad_libm_candidates())
        handle = Libdl.dlopen_e(path)
        (isnothing(handle) || handle == C_NULL) && continue
        symbol = Libdl.dlsym_e(handle, :pow)
        (isnothing(symbol) || symbol == C_NULL) && continue
        return (; handle, path=String(path), symbol_name="pow", symbol)
    end
    throw(Step3Error(:LIBM_POW_UNAVAILABLE,
        "could not resolve the platform libm pow symbol"))
end

const _SUPERRAD_LIBM_POW = _superrad_resolve_libm_pow()

"""Return the platform libm identity used for SuperRad Float64 powers."""
superrad_libm_identity() =
    (path=_SUPERRAD_LIBM_POW.path, symbol=_SUPERRAD_LIBM_POW.symbol_name)

@inline _superrad_float64_pow(base::Float64, exponent::Real) =
    ccall(_SUPERRAD_LIBM_POW.symbol, Cdouble, (Cdouble, Cdouble),
          base, Float64(exponent))
const SUPERRAD_RUNTIME_FILE_SHA256 = (
    "rel_sca_cloud.py" => SUPERRAD_SOURCE_SHA256,
    "data/m1_sc_mds.npz" => SUPERRAD_GRID_SHA256,
    "data/sc_fits.npz" => SUPERRAD_FITS_SHA256,
    "data/m2_sc_mds.npz" => SUPERRAD_M2_RESOURCE_SHA256,
    "data/scalar_freqshift_m1_interp.npz" => SUPERRAD_FREQSHIFT_RESOURCE_SHA256,
    "data/sc_sat_gw.npz" => SUPERRAD_SATURATION_RESOURCE_SHA256)
const SUPERRAD_GRID_SHAPE = (320, 320)
const SUPERRAD_ILL_CONDITIONED_RCOND = 1000 * eps(Float64)
const SUPERRAD_BROAD_SIMPLEX_TOLERANCE = sqrt(eps(Float64))

struct SuperRadFitData
    fits::SuperRadFits
    source_sha256::String
    coefficients_sha256::String
end

struct SuperRadGridData
    y::Vector{Float64}
    spin::Vector{Float64}
    wr::Vector{Float64}
    wi::Vector{Float64}
    source_sha256::String
    ordered_data_sha256::String
    shape::Tuple{Int,Int}
end

const SUPERRAD_TRIANGULATION_MAGIC = Vector{UInt8}(codeunits("CYAX252-SR-TRI"))
const SUPERRAD_TRIANGULATION_VERSION = UInt16(1)
const SUPERRAD_TRIANGULATION_HEADER_BYTES = length(SUPERRAD_TRIANGULATION_MAGIC) + 24
const SUPERRAD_TRIANGULATION_MAX_POINTS = prod(SUPERRAD_GRID_SHAPE)
const SUPERRAD_FIND_SIMPLEX_TOLERANCE = 100 * eps(Float64)

const SUPERRAD_TRIANGULATION_ROLE_CODES =
    ((:wr, UInt8(1)), (:wi, UInt8(2)),
     (:wr_boundary, UInt8(3)), (:wi_boundary, UInt8(4)))

function _superrad_role_code(role::Symbol)
    for (candidate, code) in SUPERRAD_TRIANGULATION_ROLE_CODES
        role === candidate && return code
    end
    throw(Step3Error(:INVALID_TRIANGULATION_ROLE,
                     "unknown SuperRad triangulation role"))
end

function _superrad_code_role(code::UInt8)
    for (role, candidate) in SUPERRAD_TRIANGULATION_ROLE_CODES
        code == candidate && return role
    end
    throw(Step3Error(:INVALID_TRIANGULATION_ROLE,
                     "SuperRad triangulation file has an unknown role code"))
end

function _write_le_u16(io::IO, value::UInt16)
    write(io, UInt8(value & 0x00ff))
    write(io, UInt8(value >> 8))
end

function _write_le_u64(io::IO, value::UInt64)
    for shift in 0:8:56
        write(io, UInt8((value >> shift) & UInt64(0xff)))
    end
end

function _read_le_u16(bytes::AbstractVector{UInt8}, position::Int)
    return UInt16(bytes[position]) | (UInt16(bytes[position + 1]) << 8)
end

function _read_le_u64(bytes::AbstractVector{UInt8}, position::Int)
    value = zero(UInt64)
    for byte_index in 0:7
        value |= UInt64(bytes[position + byte_index]) << (8 * byte_index)
    end
    return value
end

"""Encode source-ordered Qhull points and zero-based simplex rows.

Schema v1 is little-endian: magic, version, role code, coordinate count (2),
simplex arity (3), zero-based index flag (0), IEEE-754 binary64 flag (1),
byte-order flag (1), UInt64 point and simplex counts, then row-major `(y,a)`
Float64 pairs and row-major UInt64 simplex triples. Converting SciPy's signed
integer indices to UInt64 is lossless after nonnegative/range validation.
The point rows are the explicit source point order to which all simplex indices
refer; binding adds a bitwise mapping from each ordered `(y,a)` row to the
flattened C-order SuperRad resource. No Delaunay/Qhull rebuild occurs in Julia.
"""
function encode_superrad_triangulation(role::Symbol,
                                      points::AbstractMatrix{Float64},
                                      simplices::AbstractMatrix{<:Integer})
    size(points, 2) == 2 ||
        throw(Step3Error(:INVALID_TRIANGULATION, "point rows must have coordinate order (y,a)"))
    size(simplices, 2) == 3 ||
        throw(Step3Error(:INVALID_TRIANGULATION, "simplex rows must contain three indices"))
    npoints, nsimplices = size(points, 1), size(simplices, 1)
    3 <= npoints <= SUPERRAD_TRIANGULATION_MAX_POINTS ||
        throw(Step3Error(:INVALID_TRIANGULATION, "point count is outside the frozen resource bound"))
    1 <= nsimplices <= 2 * npoints ||
        throw(Step3Error(:INVALID_TRIANGULATION, "simplex count is outside the planar bound"))
    all(isfinite, points) ||
        throw(Step3Error(:INVALID_TRIANGULATION, "triangulation points must be finite"))

    io = IOBuffer()
    write(io, SUPERRAD_TRIANGULATION_MAGIC)
    _write_le_u16(io, SUPERRAD_TRIANGULATION_VERSION)
    write(io, _superrad_role_code(role))
    write(io, UInt8(2), UInt8(3), UInt8(0), UInt8(1), UInt8(1))
    _write_le_u64(io, UInt64(npoints))
    _write_le_u64(io, UInt64(nsimplices))
    for row in 1:npoints
        _write_le_u64(io, reinterpret(UInt64, points[row, 1]))
        _write_le_u64(io, reinterpret(UInt64, points[row, 2]))
    end
    for row in 1:nsimplices, column in 1:3
        index = simplices[row, column]
        index isa Signed && index < 0 &&
            throw(Step3Error(:INVALID_TRIANGULATION, "simplex index is negative"))
        unsigned_index = try
            UInt64(index)
        catch
            throw(Step3Error(:INVALID_TRIANGULATION, "simplex index does not fit UInt64"))
        end
        unsigned_index < UInt64(npoints) ||
            throw(Step3Error(:INVALID_TRIANGULATION, "simplex index is outside the point array"))
        _write_le_u64(io, unsigned_index)
    end
    return take!(io)
end

struct SuperRadTriangulation
    role::Symbol
    points::Matrix{Float64}
    simplices::Matrix{UInt64} # zero-based, in source row and vertex order
    neighbors::Matrix{Int64} # row simplex; column opposite vertex; 0 is hull
    first_incident::Vector{Int64}
    origins::Matrix{Float64}
    inverse_transforms::Array{Float64,3}
    valid_transform_mask::BitVector
    zero_area_simplices::Vector{Int64}
    ill_conditioned_simplices::Vector{Int64}
    invalid_transform_simplices::Vector{Int64}
    nonincident_points::Vector{Int64}
    ordinate_indices::Vector{Int64} # one-based indices in C-order grid arrays
    content_sha256::String
    compressed_sha256::String
    derived_state_sha256::String
end

struct SuperRadReferenceInventory
    role::Symbol
    nan_transform_simplices::Vector{Int64} # one-based source simplex rows
    nonincident_points::Vector{Int64} # one-based source point rows
    duplicate_point_pairs::Matrix{Int64} # one-based repeated-row/first-row pairs
    simplex_vertices::Matrix{UInt64} # zero-based source simplex order
    coplanar_rows::Matrix{Int64} # raw SciPy point/facet/nearest-vertex indices
    neighbors::Union{Nothing,Matrix{Int64}} # raw SciPy -1/zero-based neighbor indices
    metadata::NamedTuple
end

function SuperRadReferenceInventory(role::Symbol, nan_transform_simplices,
                                    nonincident_points, simplex_vertices,
                                    coplanar_rows, metadata::NamedTuple;
                                    duplicate_point_pairs=zeros(Int64, 0, 2),
                                    neighbors=nothing)
    required = (:source_sha256, :python_version, :numpy_version,
                :scipy_version, :qhull_version, :qhull_options)
    all(key -> haskey(metadata, key) && !isempty(string(getproperty(metadata, key))),
        required) ||
        throw(Step3Error(:INVALID_REFERENCE_INVENTORY,
                         "inventory needs source, environment and Qhull identity"))
    occursin(r"^[0-9a-f]{64}$", string(metadata.source_sha256)) ||
        throw(Step3Error(:INVALID_REFERENCE_INVENTORY,
                         "inventory source identity must be SHA-256"))
    nan_rows = Int64.(collect(nan_transform_simplices))
    nonincident = Int64.(collect(nonincident_points))
    issorted(nan_rows) && allunique(nan_rows) && all(>(0), nan_rows) ||
        throw(Step3Error(:INVALID_REFERENCE_INVENTORY,
                         "NaN-transform simplex indices must be ordered one-based rows"))
    issorted(nonincident) && allunique(nonincident) && all(>(0), nonincident) ||
        throw(Step3Error(:INVALID_REFERENCE_INVENTORY,
                         "nonincident point indices must be ordered one-based rows"))
    vertices = Matrix{UInt64}(simplex_vertices)
    size(vertices, 2) == 3 ||
        throw(Step3Error(:INVALID_REFERENCE_INVENTORY,
                         "inventory simplex incidence must have three vertices"))
    rows = Matrix{Int64}(coplanar_rows)
    size(rows, 2) == 3 ||
        throw(Step3Error(:INVALID_REFERENCE_INVENTORY,
                         "coplanar inventory rows must have point/facet/nearest-vertex columns"))
    duplicates = Matrix{Int64}(duplicate_point_pairs)
    size(duplicates, 2) == 2 ||
        throw(Step3Error(:INVALID_REFERENCE_INVENTORY,
                         "duplicate point inventory must have repeated/first-row columns"))
    all(row -> row[1] > row[2] > 0, eachrow(duplicates)) &&
        issorted(collect(eachrow(duplicates)); by=first) ||
        throw(Step3Error(:INVALID_REFERENCE_INVENTORY,
                         "duplicate point rows must be ordered one-based repeated/first pairs"))
    reference_neighbors = isnothing(neighbors) ? nothing : Matrix{Int64}(neighbors)
    if !isnothing(reference_neighbors)
        size(reference_neighbors) == (size(vertices, 1), 3) &&
            all(index -> -1 <= index < size(vertices, 1), reference_neighbors) ||
            throw(Step3Error(:INVALID_REFERENCE_INVENTORY,
                             "SciPy neighbor rows must use -1 or zero-based simplex indices"))
    end
    return SuperRadReferenceInventory(role, nan_rows, nonincident, duplicates,
                                      vertices, rows, reference_neighbors, metadata)
end

function _superrad_duplicate_coordinate_pairs(points::AbstractMatrix{Float64})
    size(points, 2) == 2 || throw(DimensionMismatch("SuperRad points need (y,a) columns"))
    first_row = Dict{Tuple{UInt64,UInt64},Int64}()
    pairs = Tuple{Int64,Int64}[]
    for row in axes(points, 1)
        all(isfinite, view(points, row, :)) ||
            throw(Step3Error(:INVALID_TRIANGULATION,
                             "triangulation coordinates must be finite for duplicate inventory"))
        key = (reinterpret(UInt64, iszero(points[row, 1]) ? 0.0 : points[row, 1]),
               reinterpret(UInt64, iszero(points[row, 2]) ? 0.0 : points[row, 2]))
        previous = get(first_row, key, Int64(0))
        if previous == 0
            first_row[key] = Int64(row)
        else
            push!(pairs, (Int64(row), previous))
        end
    end
    matrix = Matrix{Int64}(undef, length(pairs), 2)
    for (index, pair) in enumerate(pairs)
        matrix[index, 1], matrix[index, 2] = pair
    end
    return matrix
end

function verify_superrad_reference_inventory(data::SuperRadTriangulation,
                                             inventory::SuperRadReferenceInventory)
    inventory.role === data.role ||
        throw(Step3Error(:INVALID_REFERENCE_INVENTORY,
                         "reference inventory role differs from the triangulation"))
    inventory.simplex_vertices == data.simplices ||
        throw(Step3Error(:SUPERRAD_INVENTORY_MISMATCH,
                         "reference and Julia simplex vertex incidence differs"))
    if !isnothing(inventory.neighbors)
        normalized_neighbors = map(index -> index < 0 ? 0 : index + 1,
                                   inventory.neighbors)
        normalized_neighbors == data.neighbors ||
            throw(Step3Error(:SUPERRAD_INVENTORY_MISMATCH,
                             "reference SciPy and reconstructed Julia neighbors differ"))
    end
    inventory.duplicate_point_pairs == _superrad_duplicate_coordinate_pairs(data.points) ||
        throw(Step3Error(:SUPERRAD_INVENTORY_MISMATCH,
                         "reference and Julia duplicate point rows differ"))
    inventory.nan_transform_simplices == data.invalid_transform_simplices ||
        throw(Step3Error(:SUPERRAD_INVENTORY_MISMATCH,
                         "reference NaN-transform rows differ from Julia invalid transforms"))
    inventory.nonincident_points == data.nonincident_points ||
        throw(Step3Error(:SUPERRAD_INVENTORY_MISMATCH,
                         "reference and Julia nonincident point sets differ"))
    npoints, nsimplices = size(data.points, 1), size(data.simplices, 1)
    for row in axes(inventory.coplanar_rows, 1)
        point, facet, nearest = inventory.coplanar_rows[row, :]
        (0 <= point < npoints && 0 <= facet < nsimplices &&
         0 <= nearest < npoints) ||
            throw(Step3Error(:INVALID_REFERENCE_INVENTORY,
                             "coplanar row index is outside the source point/simplex arrays"))
    end
    io = IOBuffer()
    print(io, "cyax252-superrad-reference-inventory-v1\n", data.role, '\n')
    for key in keys(inventory.metadata)
        print(io, key, '=', getproperty(inventory.metadata, key), '\n')
    end
    for (label, values) in (("nan", inventory.nan_transform_simplices),
                            ("nonincident", inventory.nonincident_points),
                            ("duplicate-pairs", inventory.duplicate_point_pairs),
                            ("vertices", inventory.simplex_vertices),
                            ("coplanar", inventory.coplanar_rows),
                            ("neighbors", isnothing(inventory.neighbors) ?
                                zeros(Int64, 0, 3) : inventory.neighbors))
        print(io, label, ':', size(values), '\n')
        write(io, reinterpret(UInt8, vec(values)))
    end
    return bytes2hex(SHA.sha256(take!(io)))
end

function superrad_triangulation_inventory(data::SuperRadTriangulation)
    duplicate_point_pairs = _superrad_duplicate_coordinate_pairs(data.points)
    return (role=data.role,
            simplex_vertices=copy(data.simplices),
            neighbors=copy(data.neighbors),
            nan_transform_simplices=copy(data.invalid_transform_simplices),
            zero_area_simplices=copy(data.zero_area_simplices),
            ill_conditioned_simplices=copy(data.ill_conditioned_simplices),
            invalid_transform_simplices=copy(data.invalid_transform_simplices),
            nonincident_points=copy(data.nonincident_points),
            duplicate_point_pairs,
            coplanar_count=0,
            coplanar_rows=zeros(Int64, 0, 3),
            transforms_persisted=false)
end

function _triangulation_derived_sha256(neighbors, first_incident, origins,
                                       inverse_transforms, valid_transform_mask,
                                       zero_area_simplices, ill_conditioned_simplices,
                                       invalid_transform_simplices, nonincident_points,
                                       ordinate_indices)
    io = IOBuffer()
    print(io, "cyax252-superrad-triangulation-derived-v1\n")
    for array in (neighbors, first_incident, origins, inverse_transforms,
                  valid_transform_mask, zero_area_simplices,
                  ill_conditioned_simplices, invalid_transform_simplices,
                  nonincident_points, ordinate_indices)
        print(io, size(array), '\n')
        write(io, reinterpret(UInt8, vec(array)))
    end
    return bytes2hex(SHA.sha256(take!(io)))
end

function _build_superrad_triangulation(role::Symbol, points::Matrix{Float64},
                                       simplices::Matrix{UInt64},
                                       content_sha256::String,
                                       compressed_sha256::String;
                                       ordinate_indices::Vector{Int64}=zeros(Int64, size(points, 1)))
    npoints, nsimplices = size(points, 1), size(simplices, 1)
    size(points, 2) == 2 && size(simplices, 2) == 3 ||
        throw(Step3Error(:INVALID_TRIANGULATION, "triangulation array shapes are invalid"))
    length(ordinate_indices) == npoints ||
        throw(Step3Error(:INVALID_TRIANGULATION, "ordinate index count differs from point count"))
    neighbors = zeros(Int64, nsimplices, 3)
    first_incident = zeros(Int64, npoints)
    origins = Matrix{Float64}(undef, nsimplices, 2)
    inverse_transforms = Array{Float64,3}(undef, 2, 2, nsimplices)
    fill!(inverse_transforms, NaN)
    valid_transform_mask = falses(nsimplices)
    zero_area_simplices = Int64[]
    ill_conditioned_simplices = Int64[]
    invalid_transform_simplices = Int64[]
    edge_owner = Dict{Tuple{UInt64,UInt64},Tuple{Int64,Int64}}()
    simplex_keys = Set{NTuple{3,UInt64}}()

    for triangle in 1:nsimplices
        i1, i2, i3 = simplices[triangle, 1], simplices[triangle, 2], simplices[triangle, 3]
        (i1 != i2 && i1 != i3 && i2 != i3) ||
            throw(Step3Error(:INVALID_TRIANGULATION, "simplex has repeated vertex indices"))
        (i1 < UInt64(npoints) && i2 < UInt64(npoints) && i3 < UInt64(npoints)) ||
            throw(Step3Error(:INVALID_TRIANGULATION, "simplex index is outside the point array"))
        simplex_key = Tuple(sort!(UInt64[i1, i2, i3]))
        simplex_key in simplex_keys &&
            throw(Step3Error(:INVALID_TRIANGULATION, "triangulation contains a duplicate simplex"))
        push!(simplex_keys, simplex_key)

        p1, p2, p3 = Int(i1) + 1, Int(i2) + 1, Int(i3) + 1
        x1, y1 = points[p1, 1], points[p1, 2]
        x2, y2 = points[p2, 1], points[p2, 2]
        x3, y3 = points[p3, 1], points[p3, 2]
        dx1, dy1 = x1 - x3, y1 - y3
        dx2, dy2 = x2 - x3, y2 - y3
        determinant = dx1 * dy2 - dx2 * dy1
        origins[triangle, 1], origins[triangle, 2] = x3, y3
        if !isfinite(determinant)
            push!(invalid_transform_simplices, triangle)
        elseif iszero(determinant)
            push!(zero_area_simplices, triangle)
            push!(invalid_transform_simplices, triangle)
        else
            inverse = (dy2 / determinant, -dx2 / determinant,
                       -dy1 / determinant, dx1 / determinant)
            if all(isfinite, inverse)
                # SciPy's transform screen uses the matrix 1-norm and its
                # reciprocal condition estimate, not the infinity norm.
                matrix_norm = max(abs(dx1) + abs(dy1), abs(dx2) + abs(dy2))
                inverse_norm = max(abs(inverse[1]) + abs(inverse[3]),
                                   abs(inverse[2]) + abs(inverse[4]))
                reciprocal_condition = inv(matrix_norm * inverse_norm)
                if isfinite(reciprocal_condition) &&
                   reciprocal_condition >= SUPERRAD_ILL_CONDITIONED_RCOND
                    inverse_transforms[1, 1, triangle] = inverse[1]
                    inverse_transforms[1, 2, triangle] = inverse[2]
                    inverse_transforms[2, 1, triangle] = inverse[3]
                    inverse_transforms[2, 2, triangle] = inverse[4]
                    valid_transform_mask[triangle] = true
                else
                    push!(ill_conditioned_simplices, triangle)
                    push!(invalid_transform_simplices, triangle)
                end
            else
                push!(ill_conditioned_simplices, triangle)
                push!(invalid_transform_simplices, triangle)
            end
        end

        for (vertex, point_index) in enumerate((i1, i2, i3))
            first_incident[Int(point_index) + 1] == 0 &&
                (first_incident[Int(point_index) + 1] = triangle)
            edge_vertices = vertex == 1 ? (i2, i3) :
                            vertex == 2 ? (i1, i3) : (i1, i2)
            edge = edge_vertices[1] < edge_vertices[2] ? edge_vertices :
                   (edge_vertices[2], edge_vertices[1])
            if haskey(edge_owner, edge)
                other_triangle, other_vertex = edge_owner[edge]
                neighbors[other_triangle, other_vertex] == 0 ||
                    throw(Step3Error(:INVALID_TRIANGULATION, "edge belongs to more than two simplices"))
                neighbors[other_triangle, other_vertex] = triangle
                neighbors[triangle, vertex] = other_triangle
            else
                edge_owner[edge] = (triangle, vertex)
            end
        end
    end

    nonincident_points = Int64.(findall(iszero, first_incident))
    state_sha256 = _triangulation_derived_sha256(
        neighbors, first_incident, origins, inverse_transforms,
        valid_transform_mask, zero_area_simplices, ill_conditioned_simplices,
        invalid_transform_simplices, nonincident_points, ordinate_indices)
    return SuperRadTriangulation(role, points, simplices, neighbors, first_incident,
                                 origins, inverse_transforms, valid_transform_mask,
                                 zero_area_simplices, ill_conditioned_simplices,
                                 invalid_transform_simplices, nonincident_points,
                                 ordinate_indices,
                                 content_sha256, compressed_sha256, state_sha256)
end

"""Parse a schema-v1 geometry payload after its content hash is checked."""
function parse_superrad_triangulation(bytes::AbstractVector{UInt8};
                                      expected_role::Union{Nothing,Symbol}=nothing,
                                      compressed_sha256::AbstractString="")
    length(bytes) >= SUPERRAD_TRIANGULATION_HEADER_BYTES ||
        throw(Step3Error(:INVALID_TRIANGULATION, "geometry payload is shorter than its header"))
    bytes[1:length(SUPERRAD_TRIANGULATION_MAGIC)] == SUPERRAD_TRIANGULATION_MAGIC ||
        throw(Step3Error(:INVALID_TRIANGULATION, "geometry payload magic differs"))
    position = length(SUPERRAD_TRIANGULATION_MAGIC) + 1
    version = _read_le_u16(bytes, position)
    position += 2
    version == SUPERRAD_TRIANGULATION_VERSION ||
        throw(Step3Error(:INVALID_TRIANGULATION, "geometry schema version is unsupported"))
    role = _superrad_code_role(bytes[position])
    position += 1
    (bytes[position] == 2 && bytes[position + 1] == 3 && bytes[position + 2] == 0 &&
     bytes[position + 3] == 1 && bytes[position + 4] == 1) ||
        throw(Step3Error(:INVALID_TRIANGULATION, "geometry encoding flags differ from schema v1"))
    position += 5
    isnothing(expected_role) || role === expected_role ||
        throw(Step3Error(:INVALID_TRIANGULATION_ROLE, "geometry role differs from the expected binding"))
    npoints_u64 = _read_le_u64(bytes, position)
    position += 8
    nsimplices_u64 = _read_le_u64(bytes, position)
    position += 8
    (3 <= npoints_u64 <= SUPERRAD_TRIANGULATION_MAX_POINTS &&
     1 <= nsimplices_u64 <= 2 * npoints_u64) ||
        throw(Step3Error(:INVALID_TRIANGULATION, "geometry counts exceed the frozen resource bounds"))
    npoints, nsimplices = Int(npoints_u64), Int(nsimplices_u64)
    expected_bytes = SUPERRAD_TRIANGULATION_HEADER_BYTES + 16 * npoints + 24 * nsimplices
    length(bytes) == expected_bytes ||
        throw(Step3Error(:INVALID_TRIANGULATION, "geometry payload length differs from its counts"))

    points = Matrix{Float64}(undef, npoints, 2)
    for row in 1:npoints, column in 1:2
        points[row, column] = reinterpret(Float64, _read_le_u64(bytes, position))
        position += 8
    end
    all(isfinite, points) ||
        throw(Step3Error(:INVALID_TRIANGULATION, "geometry coordinates must be finite"))
    simplices = Matrix{UInt64}(undef, nsimplices, 3)
    for row in 1:nsimplices, column in 1:3
        simplices[row, column] = _read_le_u64(bytes, position)
        position += 8
    end
    content_sha256 = bytes2hex(SHA.sha256(bytes))
    compressed_digest = String(compressed_sha256)
    (isempty(compressed_digest) || occursin(r"^[0-9a-f]{64}$", compressed_digest)) ||
        throw(Step3Error(:INVALID_IDENTITY, "compressed geometry identity is not SHA-256"))
    return _build_superrad_triangulation(role, points, simplices,
                                         content_sha256, compressed_digest)
end

function verify_superrad_triangulation(data::SuperRadTriangulation)
    content = encode_superrad_triangulation(data.role, data.points, data.simplices)
    bytes2hex(SHA.sha256(content)) == data.content_sha256 ||
        throw(Step3Error(:SUPERRAD_DATA_MUTATED, "bound triangulation points or simplices changed"))
    _triangulation_derived_sha256(
        data.neighbors, data.first_incident, data.origins, data.inverse_transforms,
        data.valid_transform_mask, data.zero_area_simplices,
        data.ill_conditioned_simplices, data.invalid_transform_simplices,
        data.nonincident_points, data.ordinate_indices) ==
        data.derived_state_sha256 ||
        throw(Step3Error(:SUPERRAD_DATA_MUTATED, "derived triangulation lookup data changed"))
    return data.content_sha256
end

"""Read and verify a plain role-bound geometry asset before decoding it.

The payload uses the `CYAX252-SR-TRI` binary format documented by
`encode_superrad_triangulation`: an ordered point table followed by ordered
zero-based simplex rows. Its schema, role and content SHA-256 are checked
before decoding.
"""
function read_superrad_triangulation_asset(bytes::AbstractVector{UInt8};
        expected_role::Symbol, expected_schema_version::Integer,
        expected_content_sha256::AbstractString)
    occursin(r"^[0-9a-f]{64}$", expected_content_sha256) ||
        throw(Step3Error(:INVALID_IDENTITY, "triangulation content identity is not SHA-256"))
    expected_schema_version == SUPERRAD_TRIANGULATION_VERSION ||
        throw(Step3Error(:INVALID_TRIANGULATION,
                         "geometry manifest schema version is unsupported"))
    bytes2hex(SHA.sha256(bytes)) == expected_content_sha256 ||
        throw(Step3Error(:SUPERRAD_IDENTITY_MISMATCH,
                         "plain triangulation content digest differs"))
    return parse_superrad_triangulation(bytes; expected_role)
end

"""Read a plain geometry asset using its role, schema and content identities."""
function load_superrad_triangulation(path::AbstractString;
        expected_role::Symbol, expected_schema_version::Integer,
        expected_content_sha256::AbstractString)
    isfile(path) || throw(Step3Error(:SUPERRAD_RESOURCE_UNAVAILABLE,
                                     "bound SuperRad plain geometry file is unavailable"))
    return read_superrad_triangulation_asset(read(path); expected_role,
        expected_schema_version, expected_content_sha256)
end

function bind_superrad_triangulation(data::SuperRadTriangulation,
                                     grid::SuperRadGridData;
                                     reference_inventory::Union{Nothing,SuperRadReferenceInventory}=nothing)
    verify_superrad_grid_data(grid)
    verify_superrad_triangulation(data)
    inventory_sha256 = isnothing(reference_inventory) ? nothing :
        verify_superrad_reference_inventory(data, reference_inventory)
    point_lookup = Dict{Tuple{UInt64,UInt64},Vector{Int64}}()
    for index in eachindex(grid.y)
        isfinite(grid.y[index]) && isfinite(grid.spin[index]) ||
            throw(Step3Error(:INVALID_SUPERRAD_GRID, "grid coordinates must be finite"))
        key = (reinterpret(UInt64, grid.y[index]), reinterpret(UInt64, grid.spin[index]))
        push!(get!(point_lookup, key, Int64[]), Int64(index))
    end
    ordinate_indices = Vector{Int64}(undef, size(data.points, 1))
    point_uses = Dict{Tuple{UInt64,UInt64},Int}()
    for point in axes(data.points, 1)
        key = (reinterpret(UInt64, data.points[point, 1]),
               reinterpret(UInt64, data.points[point, 2]))
        candidates = get(point_lookup, key, Int64[])
        occurrence = get(point_uses, key, 0) + 1
        occurrence <= length(candidates) ||
            throw(Step3Error(:SUPERRAD_IDENTITY_MISMATCH,
                             "triangulation points do not map bitwise to the bound C-order resource"))
        index = candidates[occurrence]
        point_uses[key] = occurrence
        ordinate_indices[point] = index
    end
    bound = _build_superrad_triangulation(data.role, data.points, data.simplices,
                                          data.content_sha256, data.compressed_sha256;
                                          ordinate_indices)
    verify_superrad_ordinate_binding(bound, grid)
    isnothing(inventory_sha256) ||
        verify_superrad_reference_inventory(bound, reference_inventory)
    return bound
end

"""Verify the bitwise point-to-ordinate map against a frozen C-order grid."""
function verify_superrad_ordinate_binding(data::SuperRadTriangulation,
                                          grid::SuperRadGridData;
                                          verify_integrity::Bool=true)
    if verify_integrity
        verify_superrad_grid_data(grid)
        verify_superrad_triangulation(data)
    end
    length(data.ordinate_indices) == size(data.points, 1) ||
        throw(Step3Error(:UNBOUND_TRIANGULATION,
                         "triangulation point-to-ordinate map is incomplete"))
    for point in axes(data.points, 1)
        ordinate = data.ordinate_indices[point]
        1 <= ordinate <= length(grid.y) ||
            throw(Step3Error(:UNBOUND_TRIANGULATION,
                             "triangulation point maps outside the flattened grid"))
        reinterpret(UInt64, data.points[point, 1]) ==
            reinterpret(UInt64, grid.y[ordinate]) &&
        reinterpret(UInt64, data.points[point, 2]) ==
            reinterpret(UInt64, grid.spin[ordinate]) ||
            throw(Step3Error(:SUPERRAD_IDENTITY_MISMATCH,
                             "triangulation point-to-ordinate map differs bitwise from the grid"))
    end
    return data.ordinate_indices
end

"""Require the reference point rows to use the frozen grid's C-order indices."""
function verify_superrad_ordinate_identity(data::SuperRadTriangulation)
    expected = Int64.(1:size(data.points, 1))
    data.ordinate_indices == expected ||
        throw(Step3Error(:SUPERRAD_IDENTITY_MISMATCH,
                         "triangulation ordinate indices are not the C-order identity map"))
    return true
end

"""Compare imported interpolation ordinates to Julia's flattened array bitwise."""
function verify_superrad_ordinate_values(values::AbstractVector{Float64},
                                         expected::AbstractVector{Float64};
                                         role::Symbol)
    role in (:wr, :wi, :wr_boundary, :wi_boundary) ||
        throw(Step3Error(:INVALID_TRIANGULATION_ROLE,
                         "unknown ordinate role"))
    length(values) == length(expected) ||
        throw(Step3Error(:SUPERRAD_IDENTITY_MISMATCH,
                         "reference and Julia ordinate counts differ"))
    reinterpret(UInt64, values) == reinterpret(UInt64, expected) ||
        throw(Step3Error(:SUPERRAD_IDENTITY_MISMATCH,
                         "reference and Julia C-order ordinate bits differ"))
    return bytes2hex(SHA.sha256(reinterpret(UInt8, values)))
end

struct SuperRadTriangulationSet
    wr::SuperRadTriangulation
    wi::SuperRadTriangulation
    boundary_binding::Symbol
    wr_boundary::Union{Nothing,SuperRadTriangulation}
    wi_boundary::Union{Nothing,SuperRadTriangulation}
    function SuperRadTriangulationSet(wr, wi; boundary_binding::Symbol,
                                      wr_boundary=nothing, wi_boundary=nothing)
        wr isa SuperRadTriangulation && wr.role === :wr ||
            throw(Step3Error(:INVALID_TRIANGULATION_ROLE, "wr binding must use role :wr"))
        wi isa SuperRadTriangulation && wi.role === :wi ||
            throw(Step3Error(:INVALID_TRIANGULATION_ROLE, "wi binding must use role :wi"))
        for geometry in (wr, wi)
            verify_superrad_triangulation(geometry)
            all(>(0), geometry.ordinate_indices) ||
                throw(Step3Error(:UNBOUND_TRIANGULATION,
                                 "triangulation set must bind every point to the flattened resource"))
        end
        if boundary_binding === :shared_hull
            (isnothing(wr_boundary) && isnothing(wi_boundary)) ||
                throw(Step3Error(:INVALID_TRIANGULATION_ROLE,
                                 "shared-hull binding must explicitly omit separate boundary assets"))
        elseif boundary_binding === :separate_triangulations
            wr_boundary isa SuperRadTriangulation && wr_boundary.role === :wr_boundary ||
                throw(Step3Error(:INVALID_TRIANGULATION_ROLE,
                                 "separate boundary binding requires :wr_boundary geometry"))
            wi_boundary isa SuperRadTriangulation && wi_boundary.role === :wi_boundary ||
                throw(Step3Error(:INVALID_TRIANGULATION_ROLE,
                                 "separate boundary binding requires :wi_boundary geometry"))
            for geometry in (wr_boundary, wi_boundary)
                verify_superrad_triangulation(geometry)
                all(>(0), geometry.ordinate_indices) ||
                    throw(Step3Error(:UNBOUND_TRIANGULATION,
                                     "boundary triangulation must bind every point to the flattened resource"))
            end
        else
            throw(Step3Error(:INVALID_TRIANGULATION_ROLE,
                             "boundary binding must explicitly select shared or separate geometry"))
        end
        new(wr, wi, boundary_binding, wr_boundary, wi_boundary)
    end
end

function verify_superrad_triangulation_set(data::SuperRadTriangulationSet)
    geometries = data.boundary_binding === :shared_hull ?
        (data.wr, data.wi) :
        (data.wr, data.wi, data.wr_boundary, data.wi_boundary)
    return Tuple(verify_superrad_triangulation(geometry) for geometry in geometries)
end

function bind_superrad_triangulation_set(data::SuperRadTriangulationSet,
                                         grid::SuperRadGridData)
    wr = bind_superrad_triangulation(data.wr, grid)
    wi = bind_superrad_triangulation(data.wi, grid)
    if data.boundary_binding === :shared_hull
        return SuperRadTriangulationSet(wr, wi; boundary_binding=:shared_hull)
    end
    wr_boundary = bind_superrad_triangulation(data.wr_boundary, grid)
    wi_boundary = bind_superrad_triangulation(data.wi_boundary, grid)
    return SuperRadTriangulationSet(wr, wi; boundary_binding=:separate_triangulations,
                                    wr_boundary, wi_boundary)
end

function _simplex_weights(data::SuperRadTriangulation, simplex::Int,
                          y::Float64, spin::Float64)
    data.valid_transform_mask[simplex] ||
        throw(Step3Error(:INVALID_SIMPLEX_TRANSFORM,
                         "simplex has no usable barycentric transform"))
    dx, da = y - data.origins[simplex, 1], spin - data.origins[simplex, 2]
    λ1 = data.inverse_transforms[1, 1, simplex] * dx +
         data.inverse_transforms[1, 2, simplex] * da
    λ2 = data.inverse_transforms[2, 1, simplex] * dx +
         data.inverse_transforms[2, 2, simplex] * da
    λ3 = 1.0 - λ1 - λ2
    return (λ1, λ2, λ3)
end

_simplex_contains(weights::NTuple{3,Float64}) =
    all(weight -> -SUPERRAD_FIND_SIMPLEX_TOLERANCE <= weight <=
                  1.0 + SUPERRAD_FIND_SIMPLEX_TOLERANCE, weights)

function _broad_shared_face_contains(weights::NTuple{3,Float64},
                                     shared_face_opposite::Int)
    all(index -> weights[index] <= 1.0 + SUPERRAD_FIND_SIMPLEX_TOLERANCE &&
        weights[index] >= (index == shared_face_opposite ?
            -SUPERRAD_BROAD_SIMPLEX_TOLERANCE :
            -SUPERRAD_FIND_SIMPLEX_TOLERANCE), 1:3)
end

function _valid_neighbor_across_invalid(data::SuperRadTriangulation,
                                        invalid_simplex::Int,
                                        y::Float64, spin::Float64)
    for opposite in 1:3
        neighbor = data.neighbors[invalid_simplex, opposite]
        (neighbor != 0 && data.valid_transform_mask[neighbor]) || continue
        shared_face_opposite = findfirst(==(invalid_simplex),
                                         view(data.neighbors, neighbor, :))
        isnothing(shared_face_opposite) && continue
        weights = _simplex_weights(data, neighbor, y, spin)
        _broad_shared_face_contains(weights, shared_face_opposite) &&
            return (simplex=neighbor, weights=weights)
    end
    return nothing
end

function _ordered_superrad_scan(data::SuperRadTriangulation,
                                y::Float64, spin::Float64)
    for simplex in axes(data.simplices, 1)
        if data.valid_transform_mask[simplex]
            weights = _simplex_weights(data, simplex, y, spin)
            _simplex_contains(weights) && return (simplex=simplex, weights=weights)
        else
            neighbor = _valid_neighbor_across_invalid(data, simplex, y, spin)
            isnothing(neighbor) || return neighbor
        end
    end
    return nothing
end

function _locate_superrad_simplex(data::SuperRadTriangulation,
                                  y::Float64, spin::Float64)
    # LinearNDInterpolator rejects beyond the source point bounding box before
    # trying any simplex or neighbor. The source's upper/lower comparisons are
    # strict, so the tolerance boundary itself remains searchable.
    eps_box = SUPERRAD_FIND_SIMPLEX_TOLERANCE
    min_y, max_y = extrema(@view data.points[:, 1])
    min_spin, max_spin = extrema(@view data.points[:, 2])
    (y < min_y - eps_box || y > max_y + eps_box ||
     spin < min_spin - eps_box || spin > max_spin + eps_box) && return nothing
    # This port is intentionally not a literal SciPy walk: the source begins
    # its lifted-facet walk at simplex zero and crosses the first negative
    # barycentric coordinate; this local locator seeds from the nearest vertex
    # and crosses argmin(weights). Its transforms use the fixed 2×2 adjugate
    # formula rather than SciPy's LU solve. The ordered scan below is the
    # fail-closed fallback; the frozen boundary and neighbor inventories bind
    # the outcomes that this alternate search can affect.
    npoints = size(data.points, 1)
    nearest, nearest_distance = 0, Inf
    for point in 1:npoints
        dy = data.points[point, 1] - y
        da = data.points[point, 2] - spin
        distance = dy * dy + da * da
        if distance < nearest_distance
            nearest, nearest_distance = point, distance
        end
        if iszero(dy) && iszero(da)
            simplex = data.first_incident[point]
            (simplex != 0 && data.valid_transform_mask[simplex]) &&
                return (simplex=simplex, weights=_simplex_weights(data, simplex, y, spin))
        end
    end
    if nearest != 0
        simplex = data.first_incident[nearest]
        if simplex != 0 && data.valid_transform_mask[simplex]
            max_directed_iterations = 1 + fld(size(data.simplices, 1), 4)
            for _ in 1:max_directed_iterations
                weights = _simplex_weights(data, simplex, y, spin)
                _simplex_contains(weights) && return (simplex=simplex, weights=weights)
                opposite = argmin(weights)
                neighbor = data.neighbors[simplex, opposite]
                (neighbor == 0 || !data.valid_transform_mask[neighbor]) && break
                simplex = neighbor
            end
        end
    end
    # This reproduces the reference's ordered scan when a query has no usable
    # incident seed or the neighbor walk reaches an invalid simplex.
    return _ordered_superrad_scan(data, y, spin)
end

function interpolate_superrad_triangulation(data::SuperRadTriangulation,
                                            ordinates::AbstractVector{Float64},
                                            y::Real, spin::Real)
    length(data.ordinate_indices) == size(data.points, 1) ||
        throw(Step3Error(:UNBOUND_TRIANGULATION,
                         "triangulation is not bound to the flattened ordinate resource"))
    yy, aa = Float64(y), Float64(spin)
    isfinite(yy) && isfinite(aa) || return NaN
    located = _locate_superrad_simplex(data, yy, aa)
    isnothing(located) && return NaN
    simplex = located.simplex
    weights = located.weights
    value = 0.0
    for vertex in 1:3
        point_index = Int(data.simplices[simplex, vertex]) + 1
        ordinate_index = data.ordinate_indices[point_index]
        0 < ordinate_index <= length(ordinates) ||
            throw(Step3Error(:INVALID_TRIANGULATION,
                             "triangulation ordinate index is outside the bound resource"))
        value += weights[vertex] * ordinates[ordinate_index]
    end
    return value
end

function interpolate_superrad_grid_preverified(data::SuperRadGridData,
                                               triangulations::SuperRadTriangulationSet,
                                               y::Real, spin::Real)
    yy = Float64(y)
    if yy == 1.0 && triangulations.boundary_binding === :separate_triangulations
        wr_geometry, wi_geometry = triangulations.wr_boundary, triangulations.wi_boundary
    else
        wr_geometry, wi_geometry = triangulations.wr, triangulations.wi
    end
    wr = interpolate_superrad_triangulation(wr_geometry, data.wr, y, spin)
    wi = interpolate_superrad_triangulation(wi_geometry, data.wi, y, spin)
    return (wr=wr, wi=wi)
end

function interpolate_superrad_grid(data::SuperRadGridData,
                                    triangulations::SuperRadTriangulationSet,
                                    y::Real, spin::Real)
    verify_superrad_grid_data(data)
    yy = Float64(y)
    if yy == 1.0 && triangulations.boundary_binding === :separate_triangulations
        verify_superrad_ordinate_binding(triangulations.wr_boundary, data;
                                         verify_integrity=false)
        verify_superrad_ordinate_binding(triangulations.wi_boundary, data;
                                         verify_integrity=false)
    else
        verify_superrad_ordinate_binding(triangulations.wr, data;
                                         verify_integrity=false)
        verify_superrad_ordinate_binding(triangulations.wi, data;
                                         verify_integrity=false)
    end
    return interpolate_superrad_grid_preverified(data, triangulations, y, spin)
end

function _superrad_float_arrays_sha256(arrays...)
    buffer = IOBuffer()
    print(buffer, "cyax252-superrad-float-arrays-v1\tendian-bom=",
          string(Base.ENDIAN_BOM, base=16), '\n')
    for array in arrays
        print(buffer, size(array), '\n')
        write(buffer, reinterpret(UInt8, vec(array)))
    end
    return bytes2hex(SHA.sha256(take!(buffer)))
end

verify_superrad_fits_data(data::SuperRadFitData) =
    _superrad_float_arrays_sha256(data.fits.amat1, data.fits.bmat1, data.fits.cmat1) ==
        data.coefficients_sha256 ||
    throw(Step3Error(:SUPERRAD_DATA_MUTATED, "SuperRad fit coefficients changed after loading"))

function verify_superrad_grid_data(data::SuperRadGridData)
    length(data.shape) == 2 && data.shape == SUPERRAD_GRID_SHAPE ||
        throw(Step3Error(:INVALID_SUPERRAD_GRID, "SuperRad grid shape identity is invalid"))
    _ordered_superrad_grid_sha256(data.y, data.spin, data.wr, data.wi) ==
        data.ordered_data_sha256 ||
        throw(Step3Error(:SUPERRAD_DATA_MUTATED, "SuperRad grid values changed after loading"))
    return data.ordered_data_sha256
end

function load_superrad_fits(path::AbstractString;
                            expected_sha256::AbstractString=SUPERRAD_FITS_SHA256)
    archive = read_superrad_npz(path; expected_sha256)
    arrays = archive.arrays
    all(k -> haskey(arrays, k), ("amat1", "bmat1", "cmat1")) ||
        throw(Step3Error(:INVALID_SUPERRAD_FITS, "NPZ parser omitted a required fit matrix"))
    fits_arrays = (arrays["amat1"], arrays["bmat1"], arrays["cmat1"])
    all(A -> A isa Matrix{Float64}, fits_arrays) ||
        throw(Step3Error(:INVALID_SUPERRAD_FITS, "fit coefficients must retain Float64 dtype"))
    fits = SuperRadFits(fits_arrays...)
    return SuperRadFitData(fits, archive.source_sha256,
                           _superrad_float_arrays_sha256(fits.amat1, fits.bmat1,
                                                         fits.cmat1))
end

function _flatten_c_order(values::AbstractMatrix{Float64})
    return vec(permutedims(values))
end

function _ordered_superrad_grid_sha256(y, spin, wr, wi)
    length(y) == length(spin) == length(wr) == length(wi) ||
        throw(DimensionMismatch("SuperRad grid arrays must have equal flattened lengths"))
    buffer = IOBuffer()
    print(buffer, "cyax252-superrad-grid-order-v1\t", SUPERRAD_GRID_SHAPE,
          "\tendian-bom=", string(Base.ENDIAN_BOM, base=16), '\n')
    for values in (y, spin, wr, wi)
        write(buffer, reinterpret(UInt8, values))
    end
    return bytes2hex(SHA.sha256(take!(buffer)))
end

"""Hash-check and flatten the bound m=1 NPZ arrays in NumPy C order."""
function load_superrad_grid(path::AbstractString;
                            expected_sha256::AbstractString=SUPERRAD_GRID_SHA256)
    archive = read_superrad_npz(path; expected_sha256)
    arrays = archive.arrays
    keys_required = ("y", "a", "alpha", "wr", "wi")
    all(k -> haskey(arrays, k), keys_required) ||
        throw(Step3Error(:INVALID_SUPERRAD_GRID, "NPZ parser omitted a required grid matrix"))
    matrices = (arrays["y"], arrays["a"], arrays["alpha"],
                arrays["wr"], arrays["wi"])
    all(A -> A isa Matrix{Float64} && size(A) == SUPERRAD_GRID_SHAPE,
        matrices) ||
        throw(Step3Error(:INVALID_SUPERRAD_GRID,
                         "grid arrays must retain the bound 320×320 Float64 shape"))
    y, spin, _, wr, wi = map(_flatten_c_order, matrices)
    order_sha = _ordered_superrad_grid_sha256(y, spin, wr, wi)
    return SuperRadGridData(y, spin, wr, wi, archive.source_sha256, order_sha,
                            SUPERRAD_GRID_SHAPE)
end

"""Preflight the frozen SuperRad fit/grid archive schemas without decoding values."""
function preflight_superrad_archives(fits_path::AbstractString,
                                     grid_path::AbstractString;
                                     fits_sha256::AbstractString=SUPERRAD_FITS_SHA256,
                                     grid_sha256::AbstractString=SUPERRAD_GRID_SHA256)
    fits_members = Dict(
        "amat1" => (shape=(3, 4), descriptor="<f8"),
        "bmat1" => (shape=(4, 3), descriptor="<f8"),
        "cmat1" => (shape=(4, 3), descriptor="<f8"),
        "amat2" => (shape=(3, 4), descriptor="<f8"),
        "bmat2" => (shape=(3, 11), descriptor="<f8"),
        "cmat2" => (shape=(11,), descriptor="<f8"))
    grid_members = Dict(key => (shape=SUPERRAD_GRID_SHAPE, descriptor="<f8")
                        for key in ("y", "a", "alpha", "wr", "wi", "dwr"))
    fits = preflight_superrad_npz(fits_path; expected_sha256=fits_sha256,
                                  expected_members=fits_members)
    grid = preflight_superrad_npz(grid_path; expected_sha256=grid_sha256,
                                  expected_members=grid_members)
    grid_data = load_superrad_grid(grid_path; expected_sha256=grid_sha256)
    duplicate_points = _superrad_duplicate_point_inventory(grid_data.y,
                                                            grid_data.spin)
    return (fits=fits, grid=grid, duplicate_points)
end

"""Inventory duplicate `(y,a)` rows without exposing their ordinate values."""
function _superrad_duplicate_point_inventory(y::AbstractVector{Float64},
                                             spin::AbstractVector{Float64})
    length(y) == length(spin) ||
        throw(DimensionMismatch("SuperRad coordinates must have equal lengths"))
    first_row = Dict{Tuple{UInt64,UInt64},Int64}()
    duplicates = Tuple{Int64,Int64}[]
    for row in eachindex(y, spin)
        all(isfinite, (y[row], spin[row])) ||
            throw(Step3Error(:INVALID_SUPERRAD_GRID,
                             "grid coordinates must be finite for duplicate inventory"))
        key = (reinterpret(UInt64, iszero(y[row]) ? 0.0 : y[row]),
               reinterpret(UInt64, iszero(spin[row]) ? 0.0 : spin[row]))
        previous = get(first_row, key, Int64(0))
        if previous == 0
            first_row[key] = Int64(row)
        else
            push!(duplicates, (Int64(row), previous))
        end
    end
    io = IOBuffer()
    print(io, "cyax252-superrad-duplicate-points-v1\\n")
    rows = Matrix{Int64}(undef, length(duplicates), 2)
    for (index, (row, previous)) in enumerate(duplicates)
        rows[index, 1], rows[index, 2] = row, previous
    end
    write(io, reinterpret(UInt8, vec(rows)))
    return (count=size(rows, 1), rows,
            sha256=bytes2hex(SHA.sha256(take!(io))))
end

fit_real(alpha::Real, spin::Real, data::SuperRadFitData) =
    (verify_superrad_fits_data(data); fit_real(alpha, spin, data.fits))
function fit_imaginary(alpha::Real, spin::Real, data::SuperRadFitData; kwargs...)
    verify_superrad_fits_data(data)
    return fit_imaginary(alpha, spin, data.fits; kwargs...)
end

"""Evaluate the frozen m=1, beta=0.9 SuperRad y map in Float64."""
function superrad_y(alpha::Real, spin::Real;
                    m::Real=1.0, beta::Real=0.9, alpha0::Real=0.05)
    alpha64, a64 = Float64(alpha), Float64(spin)
    m64, beta64, alpha064 = Float64(m), Float64(beta), Float64(alpha0)
    all(isfinite, (alpha64, a64, m64, beta64, alpha064)) ||
        throw(Step3Error(:INVALID_MAP_INPUT, "SuperRad map input is nonfinite"))
    (alpha64 > 0 && 0 <= a64 < 1 && m64 > 0 && beta64 > 0) ||
        throw(Step3Error(:INVALID_MAP_INPUT, "SuperRad map input is outside its physical domain"))
    h = sqrt(1.0 - _superrad_float64_pow(a64, 2.0))
    omega_h = a64 / (2.0 * (1.0 + h))
    # The pinned map passes m=1 as a Python integer, so these powers stay exact.
    m_plus_one = m64 + 1.0
    m_plus_one_squared = m_plus_one * m_plus_one
    m_plus_one_fourth = m_plus_one_squared * m_plus_one_squared
    m_plus_one_sixth = m_plus_one_fourth * m_plus_one_squared
    m_squared = m64 * m64
    # Oh is NumPy Float64 after np.sqrt; its exponent-2 fast path is Oh * Oh.
    t = 9.0 * m64 * m_plus_one_squared * omega_h *
        _superrad_float64_pow(beta64, 2.0) +
        sqrt(complex(81.0 * m_squared * m_plus_one_fourth *
                     omega_h * omega_h *
                     _superrad_float64_pow(beta64, 4.0) -
                     24.0 * m_plus_one_sixth *
                     _superrad_float64_pow(beta64, 6.0), 0.0))
    (isfinite(real(t)) && isfinite(imag(t)) && !iszero(t)) ||
        throw(Step3Error(:INVALID_MAP, "SuperRad map root is zero or nonfinite"))
    cube_root_3 = _superrad_float64_pow(3.0, 1.0 / 3.0)
    complex_power = (cube_root_3 + im *
                     _superrad_float64_pow(3.0, 5.0 / 6.0)) * t^(2.0 / 3.0)
    negative_branch = 4.0 * complex(-3.0, 0.0)^(2.0 / 3.0) *
                      m_plus_one_squared * _superrad_float64_pow(beta64, 2.0)
    denominator = 6.0 * t^(1.0 / 3.0) * beta64
    (isfinite(real(denominator)) && isfinite(imag(denominator)) && !iszero(denominator)) ||
        throw(Step3Error(:INVALID_MAP, "SuperRad map denominator is zero or nonfinite"))
    A, B, D = complex_power, negative_branch, denominator
    L = real((A - B) / D)
    (isfinite(L) && !iszero(L - alpha064)) ||
        throw(Step3Error(:INVALID_MAP, "SuperRad maximum-alpha map is invalid"))
    y = (alpha64 - alpha064) / (L - alpha064)
    isfinite(y) || throw(Step3Error(:INVALID_MAP, "SuperRad y is nonfinite"))
    return (L=L, y=y, omega_h=omega_h, h=h, alpha0=alpha064,
            map_operands=(A=A, B=B, D=D))
end

"""SuperRad explicit real-frequency fit, in dimensionless r_g*omega_R."""
function fit_real(alpha::Real, spin::Real, fits::SuperRadFits)
    α, a = Float64(alpha), Float64(spin)
    all(isfinite, (α, a)) || return NaN
    (α > 0 && 0 <= a < 1 && α < 0.18) || return NaN
    spin_squared = _superrad_float64_pow(a, 2.0)
    one_minus_spin_squared = 1.0 - spin_squared
    b = sqrt(one_minus_spin_squared)
    r_fit = α * (1.0 - _superrad_float64_pow(α, 2.0) / 8.0 -
        17.0 * _superrad_float64_pow(α, 4.0) / 128.0 +
        a * _superrad_float64_pow(α, 5.0) / 12.0)
    r_fit += α * 0.0028391854462700 * _superrad_float64_pow(α, 5.0) *
             (a * b - a)
    for p in 6:8
        for q in 0:3
            r_fit += _superrad_float64_pow(α, p + 1) *
                     _superrad_float64_pow(one_minus_spin_squared, q / 2.0) *
                     fits.amat1[p - 5, q + 1]
        end
    end
    return r_fit
end

"""SuperRad explicit imaginary-frequency fit, in dimensionless r_g*W."""
@inline function _superrad_fit_imaginary_from_B(alpha::Float64, b::Float64,
        g::Float64, r_fit::Float64, omega_h::Float64, B::Float64)
    return B * (-2.0 * (1.0 + b) * g *
                _superrad_float64_pow(alpha, 9.0) * (r_fit - omega_h) / 48.0)
end

function fit_imaginary(alpha::Real, spin::Real, fits::SuperRadFits;
                       real_fit::Union{Nothing,Real}=nothing)
    α, a = Float64(alpha), Float64(spin)
    all(isfinite, (α, a)) || return NaN
    (α > 0 && 0 <= a < 1 && α < 0.18) || return NaN
    r_fit = isnothing(real_fit) ? fit_real(α, a, fits) : Float64(real_fit)
    isfinite(r_fit) || return NaN
    spin_squared = _superrad_float64_pow(a, 2.0)
    one_minus_spin_squared = 1.0 - spin_squared
    b = sqrt(one_minus_spin_squared)
    omega_h = a / (2.0 * (1.0 + b))
    delta = a - 2.0 * r_fit * (1.0 + b)
    # The source's np.sqrt makes delta a NumPy Float64; its square uses x*x.
    g = one_minus_spin_squared + delta * delta
    B = 1.0
    for p in 1:3
        for q in 0:3
            B += _superrad_float64_pow(α, p) *
                 (_superrad_float64_pow(a, q + 1) * fits.bmat1[q + 1, p] +
                  fits.cmat1[q + 1, p] *
                  _superrad_float64_pow(one_minus_spin_squared, q / 2.0))
        end
    end
    return _superrad_fit_imaginary_from_B(α, b, g, r_fit, omega_h, B)
end

"""Return the recorded operands for the forced m=1 fit comparison."""
function _superrad_fit_operands(alpha::Real, spin::Real, fits::SuperRadFits)
    α, a = Float64(alpha), Float64(spin)
    (isfinite(α) && isfinite(a) && 0 < α < 0.18 && 0 <= a < 1) ||
        return nothing
    r_fit = fit_real(α, a, fits)
    j_fit = fit_imaginary(α, a, fits; real_fit=r_fit)
    spin_squared = _superrad_float64_pow(a, 2.0)
    one_minus_spin_squared = 1.0 - spin_squared
    b = sqrt(one_minus_spin_squared)
    O = a / (2.0 * (1.0 + b))
    delta = a - 2.0 * r_fit * (1.0 + b)
    g = one_minus_spin_squared + delta * delta
    B = 1.0
    for p in 1:3
        for q in 0:3
            B += _superrad_float64_pow(α, p) *
                 (_superrad_float64_pow(a, q + 1) * fits.bmat1[q + 1, p] +
                  fits.cmat1[q + 1, p] *
                  _superrad_float64_pow(one_minus_spin_squared, q / 2.0))
        end
    end
    alpha9 = _superrad_float64_pow(α, 9.0)
    P = B * (2.0 * (1.0 + b) * g * alpha9 / 48.0)
    provenance = (O="Julia-computed", r_fit="Julia-computed",
                  j_fit="Julia-computed", P="Julia-computed",
                  B="Julia-computed", g="Julia-computed",
                  alpha9="Julia-computed")
    return (; O, r_fit, j_fit, P, B, g, alpha9, provenance)
end

"""Run the grid formula with an injected reference triangulation interpolator.

`interpolate_y_a(y, spin)` must be the frozen Qhull-compatible triangulation
adapter. This code intentionally does not choose or build a Delaunay mesh.
"""
function superrad_grid_point(alpha::Real, spin::Real, rg_eV_inverse::Real,
                             interpolate_y_a::Function)
    α, a, rg = Float64(alpha), Float64(spin), Float64(rg_eV_inverse)
    all(isfinite, (α, a, rg)) ||
        return SuperRadPoint(:UNRESOLVED, nothing, nothing, NaN, false, false,
                             false, :nonfinite_input)
    grid_domain = α >= 0.05 && 0.6 <= a <= 0.995 && 0 < rg
    grid_domain ||
        return SuperRadPoint(:UNRESOLVED, nothing, nothing, NaN, true, false,
                             false, :outside_grid_domain)
    map = try
        superrad_y(α, a)
    catch err
        err isa Step3Error || rethrow()
        return SuperRadPoint(:UNRESOLVED, nothing, nothing, NaN, false, true,
                             false, err.category)
    end
    values = interpolate_y_a(map.y, a)
    (values isa NamedTuple && haskey(values, :wr) && haskey(values, :wi)) ||
        throw(Step3Error(:INVALID_GRID_INTERPOLATOR,
                         "interpolator must return named values wr and wi"))
    wr, wi = Float64(values.wr), Float64(values.wi)
    expected_nan = map.y > 1 && isnan(wr) && isnan(wi)
    if expected_nan
        return SuperRadPoint(:NON_SUPERRADIANT, nothing, nothing, map.y,
                             true, true, true, :expected_y_gt_one_nan,
                             (L=map.L, O=map.omega_h, map_operands=map.map_operands,
                              I_r=wr, I_i=wi, r=nothing, j=nothing))
    end
    if !isfinite(wr) || !isfinite(wi)
        return SuperRadPoint(:UNRESOLVED, nothing, nothing, map.y, true, true,
                             false, map.y == 1 ? :boundary_nan : :unexpected_grid_nan,
                             (L=map.L, O=map.omega_h, map_operands=map.map_operands,
                              I_r=wr, I_i=wi, r=nothing, j=nothing))
    end
    r_dimensionless = α * wr
    # The source's imaginary path invokes its normal real-frequency path at
    # zero cloud mass; keep the signed r-O factor exactly as specified.
    w_dimensionless = -exp(wi) * (r_dimensionless - map.omega_h)
    isfinite(r_dimensionless) && isfinite(w_dimensionless) ||
        return SuperRadPoint(:UNRESOLVED, nothing, nothing, map.y, true, true,
                             false, :nonfinite_frequency,
                             (L=map.L, O=map.omega_h, map_operands=map.map_operands,
                              I_r=wr, I_i=wi, r=r_dimensionless, j=w_dimensionless))
    return SuperRadPoint(:FINITE, r_dimensionless / rg,
                         w_dimensionless / rg, map.y, true, true,
                         false, :ok,
                         (L=map.L, O=map.omega_h, map_operands=map.map_operands,
                          I_r=wr, I_i=wi, r=r_dimensionless, j=w_dimensionless))
end

function superrad_grid_point(alpha::Real, spin::Real, rg_eV_inverse::Real,
                             data::SuperRadGridData, interpolate_y_a::Function)
    try
        verify_superrad_grid_data(data)
    catch err
        err isa Step3Error || rethrow()
        return SuperRadPoint(:UNRESOLVED, nothing, nothing, NaN, false, false,
                             false, err.category)
    end
    return superrad_grid_point(alpha, spin, rg_eV_inverse,
                               (y, a) -> interpolate_y_a(data, y, a))
end

function superrad_grid_point(alpha::Real, spin::Real, rg_eV_inverse::Real,
                             data::SuperRadGridData,
                             triangulations::SuperRadTriangulationSet)
    return superrad_grid_point(alpha, spin, rg_eV_inverse,
        (y, a) -> interpolate_superrad_grid(data, triangulations, y, a))
end

function superrad_grid_point_preverified(alpha::Real, spin::Real,
                                         rg_eV_inverse::Real,
                                         data::SuperRadGridData,
                                         interpolate_y_a::Function)
    return superrad_grid_point(alpha, spin, rg_eV_inverse,
        (y, a) -> interpolate_y_a(data, y, a))
end

function superrad_grid_point_preverified(alpha::Real, spin::Real,
                                         rg_eV_inverse::Real,
                                         data::SuperRadGridData,
                                         triangulations::SuperRadTriangulationSet)
    return superrad_grid_point_preverified(alpha, spin, rg_eV_inverse, data,
        (grid, y, a) -> interpolate_superrad_grid_preverified(
            grid, triangulations, y, a))
end

"""Run production dispatch with the frozen Julia SuperRad grid and low-real fit.

The fit coefficients and triangulations are supplied by the SHA-bound readers.
Frequency scaling retains the `RateInput` Arb field at its existing precision;
only the m=1 SuperRad port and interpolator are binary64 operations.
"""
function _production_rate_with_data(input::RateInput, table::RTable,
                                    grid_data::SuperRadGridData,
                                    triangulations::SuperRadTriangulationSet,
                                    fits::SuperRadFitData,
                                    row_map::Union{Nothing,RTableRowMap};
                                    w_lookup::Function,
                                    seam_discrepancy,
                                    alpha_low::Rational=ALPHA_LOW)
    grid_callback = function (rate_input)
        mu_field = rate_input.mu_eV
        alpha_field = rate_input.alpha isa Nemo.ArbFieldElem ?
            rate_input.alpha : parent(mu_field)(Nemo.QQ(rate_input.alpha))
        rg_eV_inverse = alpha_field / mu_field
        point = isnothing(row_map) ? superrad_grid_point(
            Float64(rate_input.alpha), Float64(rate_input.spin),
            Float64(rg_eV_inverse), grid_data, triangulations) :
            superrad_grid_point_preverified(Float64(rate_input.alpha),
                Float64(rate_input.spin), Float64(rg_eV_inverse),
                grid_data, triangulations)
        return point
    end
    low_real_frequency = function (rate_input)
        dimensionless = fit_real(Float64(rate_input.alpha),
                                 Float64(rate_input.spin), fits)
        isfinite(dimensionless) || return parent(rate_input.mu_eV)(NaN)
        field = parent(rate_input.mu_eV)
        alpha_field = rate_input.alpha isa Nemo.ArbFieldElem ?
            rate_input.alpha : field(Nemo.QQ(rate_input.alpha))
        return field(dimensionless) * rate_input.mu_eV / alpha_field
    end
    if isnothing(row_map)
        return production_rate(input, table;
            superrad_grid=grid_callback,
            low_real_frequency,
            w_lookup,
            seam_discrepancy,
            alpha_low)
    end
    return production_rate_preverified(input, table, row_map;
        superrad_grid=grid_callback,
        low_real_frequency,
        w_lookup,
        seam_discrepancy,
        alpha_low)
end

function production_rate(input::RateInput, table::RTable,
                         grid_data::SuperRadGridData,
                         triangulations::SuperRadTriangulationSet,
                         fits::SuperRadFitData;
                         w_lookup::Function,
                         seam_discrepancy,
                         alpha_low::Rational=ALPHA_LOW)
    return _production_rate_with_data(input, table, grid_data, triangulations,
        fits, nothing; w_lookup, seam_discrepancy, alpha_low)
end

function production_rate_preverified(input::RateInput, table::RTable,
                                     grid_data::SuperRadGridData,
                                     triangulations::SuperRadTriangulationSet,
                                     fits::SuperRadFitData,
                                     row_map::RTableRowMap;
                                     w_lookup::Function,
                                     seam_discrepancy,
                                     alpha_low::Rational=ALPHA_LOW)
    return _production_rate_with_data(input, table, grid_data, triangulations,
        fits, row_map; w_lookup, seam_discrepancy, alpha_low)
end

function _superrad_coordinate(id::AbstractString, alpha::Float64, spin::Float64, mu::Float64)
    all(isfinite, (alpha, spin, mu)) && alpha > 0 && 0 <= spin < 1 && mu > 0 ||
        throw(Step3Error(:INVALID_COMPARISON_COORDINATE,
                         "synthetic SuperRad coordinate is outside its finite domain"))
    return (id=String(id), alpha=alpha, spin=spin, mu_eV=mu,
            rg_eV_inverse=alpha / mu)
end

"""Return the predeclared Julia-only synthetic SuperRad comparison coordinates."""
function superrad_validation_coordinates()
    mu = sqrt(2.0)
    alphas = (sqrt(2.0) / 64.0, sqrt(3.0) / 48.0, sqrt(2.0) / 20.0,
              sqrt(3.0) / 16.0, sqrt(2.0) / 8.0, sqrt(2.0) / 7.0,
              sqrt(3.0) / 2.0)
    spins = (sqrt(1.0 / 2.0), sqrt(3.0 / 5.0))
    coordinates = NamedTuple[]
    for (alpha_index, alpha) in enumerate(alphas), (spin_index, spin) in enumerate(spins)
        push!(coordinates, _superrad_coordinate(
            "irrational-$(alpha_index)-$(spin_index)", alpha, spin, mu))
    end
    controls = (("switch", 0.05, sqrt(1.0 / 2.0)),
                ("spin-low", sqrt(2.0) / 20.0, 0.6),
                ("spin-high", sqrt(2.0) / 20.0, 0.995),
                ("fit-low", sqrt(2.0) / 20.0, sqrt(1.0 / 3.0)),
                ("fit-high", sqrt(2.0) / 7.0, sqrt(1.0 / 3.0)))
    for (id, alpha, spin) in controls
        push!(coordinates, _superrad_coordinate("control-$(id)", Float64(alpha),
                                                 Float64(spin), mu))
    end
    boundary_spin = first(spins)
    boundary = superrad_y(0.05, boundary_spin).L
    for (id, alpha) in (("below", prevfloat(boundary)),
                        ("at", boundary), ("above", nextfloat(boundary)))
        push!(coordinates, _superrad_coordinate("map-boundary-$(id)", alpha,
                                                 boundary_spin, mu))
    end
    return coordinates
end

function _superrad_identity_pair(row, label::AbstractString)
    (row isa Vector && length(row) == 2) ||
        throw(Step3Error(:INVALID_JSON_SCHEMA,
                         string(label, " must be a two-string alpha/spin pair")))
    alpha = _fixed_decimal_rational(row[1], string(label, " alpha"))
    spin = _fixed_decimal_rational(row[2], string(label, " spin"))
    return (alpha=alpha, spin=spin)
end

function _superrad_decimal_rational(value, label::AbstractString)
    value isa AbstractString ||
        throw(Step3Error(:INVALID_PUBLIC_SAMPLE,
                         string(label, " must be an original decimal token")))
    text = String(value)
    matched = match(r"^([+-]?)(0|[1-9][0-9]*)(?:\.([0-9]+))?(?:[eE]([+-]?[0-9]+))?$",
                    text)
    isnothing(matched) &&
        throw(Step3Error(:INVALID_PUBLIC_SAMPLE,
                         string(label, " is not a finite decimal token")))
    exponent = isnothing(matched.captures[4]) ? 0 : parse(Int, matched.captures[4])
    abs(exponent) <= 1000 ||
        throw(Step3Error(:INVALID_PUBLIC_SAMPLE,
                         string(label, " exponent exceeds the exact parser bound")))
    fraction = something(matched.captures[3], "")
    numerator_value = parse(BigInt, string(matched.captures[2], fraction))
    matched.captures[1] == "-" && (numerator_value = -numerator_value)
    scale = exponent - length(fraction)
    return scale >= 0 ? BigRational(numerator_value * BigInt(10)^scale) :
                        BigRational(numerator_value, BigInt(10)^(-scale))
end

"""Verify the pinned public sample bytes and retain only original spin tokens."""
function parse_superrad_public_sample_spins(bytes::AbstractVector{UInt8};
        expected_sha256::AbstractString=SUPERRAD_PUBLIC_SAMPLE_SHA256,
        expected_row_count::Integer=SUPERRAD_PUBLIC_SAMPLE_ROW_COUNT)
    source_sha256 = bytes2hex(SHA.sha256(bytes))
    occursin(r"^[0-9a-f]{64}$", expected_sha256) &&
        source_sha256 == expected_sha256 ||
        throw(Step3Error(:IDENTITY_MISMATCH,
                         "public sample bytes differ from the pinned source"))
    text = String(copy(bytes))
    isvalid(text) ||
        throw(Step3Error(:INVALID_PUBLIC_SAMPLE,
                         "public sample source is not valid UTF-8"))
    spins = String[]
    for line in split(text, '\n')
        row = strip(line)
        (isempty(row) || startswith(row, "#")) && continue
        fields = split(row)
        length(fields) == 2 ||
            throw(Step3Error(:INVALID_PUBLIC_SAMPLE,
                             "each public sample data row must contain mass and spin columns"))
        mass = Float64(_superrad_decimal_rational(fields[1], "public sample mass"))
        isfinite(mass) ||
            throw(Step3Error(:INVALID_PUBLIC_SAMPLE,
                             "public sample mass is not finite in Float64"))
        spin = String(fields[2])
        value = Float64(_superrad_decimal_rational(spin, "public sample spin"))
        isfinite(value) && 0 < value < 1 ||
            throw(Step3Error(:INVALID_PUBLIC_SAMPLE,
                             "public sample spin is outside the finite physical domain"))
        push!(spins, spin)
    end
    length(spins) == expected_row_count ||
        throw(Step3Error(:IDENTITY_MISMATCH,
                         "public sample data-row count differs from the frozen count"))
    return (bytes=Vector{UInt8}(bytes), source_sha256, row_count=length(spins),
            spin_decimals=spins)
end

"""Read the frozen coordinate and named-exclusion lists from compressed identity bytes."""
function load_superrad_collision_lists(compressed_identity::AbstractVector{UInt8};
                                       decompress_zstd::Function)
    compressed_identity_sha256 = bytes2hex(SHA.sha256(compressed_identity))
    identity_bytes = decompress_zstd(compressed_identity)
    identity_bytes isa AbstractVector{UInt8} ||
        throw(Step3Error(:INVALID_IDENTITY,
                         "selection identity decompressor must return bytes"))
    identity_sha256 = bytes2hex(SHA.sha256(identity_bytes))
    identity_sha256 == FROZEN_IDENTITY_SHA256 ||
        throw(Step3Error(:IDENTITY_MISMATCH,
                         "decompressed selection identity differs from its frozen digest"))
    document = _json_object(parse_step3_json(identity_bytes), "selection identity")
    required = ("nodes", "held_out", "blind", "excluded_named")
    all(key -> haskey(document, key), required) ||
        throw(Step3Error(:INVALID_JSON_SCHEMA,
                         "selection identity omits a frozen collision-guard list"))

    node_list = load_frozen_nodes_json(identity_bytes;
        source_path="compressed frozen selection identity",
        expected_content_sha256=FROZEN_IDENTITY_SHA256,
        expected_projection_sha256=FROZEN_NODE_PROJECTION_SHA256)
    length(node_list.nodes) == 77 ||
        throw(Step3Error(:NODE_COUNT_MISMATCH,
                         "frozen selection node count must be 77"))

    held_raw = document["held_out"]
    held_raw isa Vector && length(held_raw) == 60 ||
        throw(Step3Error(:INVALID_JSON_SCHEMA,
                         "frozen held-out list must contain exactly 60 coordinates"))
    held = [_superrad_identity_pair(row, "held-out coordinate") for row in held_raw]
    allunique([(point.alpha, point.spin) for point in held]) ||
        throw(Step3Error(:INVALID_JSON_SCHEMA,
                         "frozen held-out coordinates must be unique"))

    blind = _superrad_identity_pair(document["blind"], "blind coordinate")

    exclusions_raw = document["excluded_named"]
    exclusions_raw isa Vector && length(exclusions_raw) == SUPERRAD_NAMED_EXCLUSION_COUNT ||
        throw(Step3Error(:INVALID_JSON_SCHEMA,
                         "frozen named-exclusion list must contain exactly seven rows"))
    exclusions = NamedTuple[]
    for row in exclusions_raw
        (row isa Vector && length(row) == 3) ||
            throw(Step3Error(:INVALID_JSON_SCHEMA,
                             "each named exclusion must contain ID, alpha and spin"))
        name = _json_string_value(row[1], "named exclusion ID")
        point = _superrad_identity_pair(row[2:3], "named exclusion")
        push!(exclusions, (name=name, alpha=point.alpha, spin=point.spin))
    end
    allunique(getproperty.(exclusions, :name)) &&
        allunique([(point.alpha, point.spin) for point in exclusions]) ||
        throw(Step3Error(:INVALID_JSON_SCHEMA,
                         "named exclusion IDs and coordinate pairs must be unique"))

    coordinates = Set{Tuple{BigRational,BigRational}}()
    for point in node_list.nodes
        push!(coordinates, (point.alpha, point.spin))
    end
    for point in held
        push!(coordinates, (point.alpha, point.spin))
    end
    push!(coordinates, (blind.alpha, blind.spin))

    seam_alpha = BigRational[BigInt(n)//BigInt(1000) for n in (50, 60, 70)]
    seam_spin = BigRational[BigInt(n)//BigInt(100) for n in (63, 69, 75, 81, 87, 93)]
    for alpha in seam_alpha, spin in seam_spin
        push!(coordinates, (alpha, spin))
    end
    grid_alpha = BigRational[BigInt(n)//BigInt(1000) for n in (50, 60, 70, 80, 90, 100)]
    for alpha in grid_alpha, spin in FROZEN_SPIN_AXIS
        push!(coordinates, (alpha, spin))
    end
    length(coordinates) == SUPERRAD_FROZEN_REFERENCE_COUNT ||
        throw(Step3Error(:IDENTITY_MISMATCH,
                         "frozen collision-coordinate union must contain exactly 177 pairs"))
    return (; identity_sha256, compressed_identity_sha256,
            reference_coordinates=sort!(collect(coordinates)),
            named_exclusions=exclusions,
            reference_count=length(coordinates),
            exclusion_count=length(exclusions))
end

function _superrad_float_pair_bits(alpha, spin)
    alpha64, spin64 = Float64(alpha), Float64(spin)
    all(isfinite, (alpha64, spin64)) && alpha64 > 0 && 0 < spin64 < 1 ||
        throw(Step3Error(:INVALID_COMPARISON_COORDINATE,
                         "collision guard coordinate is outside its finite domain"))
    return (reinterpret(UInt64, alpha64), reinterpret(UInt64, spin64))
end

"""Fail closed unless a synthetic batch misses frozen, excluded and public spins."""
function verify_superrad_collision_guard(batch::AbstractVector,
                                         frozen_lists::NamedTuple,
                                         public_sample::NamedTuple;
                                         expected_public_sample_sha256::AbstractString=SUPERRAD_PUBLIC_SAMPLE_SHA256,
                                         expected_public_row_count::Integer=SUPERRAD_PUBLIC_SAMPLE_ROW_COUNT)
    frozen_lists.reference_count == SUPERRAD_FROZEN_REFERENCE_COUNT &&
        length(frozen_lists.reference_coordinates) == SUPERRAD_FROZEN_REFERENCE_COUNT ||
        throw(Step3Error(:INVALID_COLLISION_GUARD,
                         "collision guard requires all 177 frozen coordinates"))
    frozen_lists.exclusion_count == SUPERRAD_NAMED_EXCLUSION_COUNT &&
        length(frozen_lists.named_exclusions) == SUPERRAD_NAMED_EXCLUSION_COUNT ||
        throw(Step3Error(:INVALID_COLLISION_GUARD,
                         "collision guard requires all seven named exclusions"))
    required_sample_fields = (:bytes, :source_sha256, :row_count, :spin_decimals)
    all(key -> haskey(public_sample, key), required_sample_fields) &&
        public_sample.bytes isa AbstractVector{UInt8} &&
        public_sample.spin_decimals isa AbstractVector ||
        throw(Step3Error(:INVALID_PUBLIC_SAMPLE,
                         "public sample spin source is incomplete"))
    public_sample_sha256 = bytes2hex(SHA.sha256(public_sample.bytes))
    occursin(r"^[0-9a-f]{64}$", expected_public_sample_sha256) &&
        public_sample_sha256 == expected_public_sample_sha256 &&
        public_sample.source_sha256 == public_sample_sha256 ||
        throw(Step3Error(:IDENTITY_MISMATCH,
                         "public sample source digest differs from the frozen source"))
    public_spin_decimals = public_sample.spin_decimals
    public_row_count = length(public_spin_decimals)
    public_sample.row_count == public_row_count ||
        throw(Step3Error(:IDENTITY_MISMATCH,
                         "public sample parser row count differs from its original spin tokens"))
    public_row_count == expected_public_row_count ||
        throw(Step3Error(:IDENTITY_MISMATCH,
                         "public sample must contribute its frozen 1,838 spin decimals"))

    frozen_bits = Set(_superrad_float_pair_bits(alpha, spin)
                      for (alpha, spin) in frozen_lists.reference_coordinates)
    exclusion_bits = Set(_superrad_float_pair_bits(point.alpha, point.spin)
                         for point in frozen_lists.named_exclusions)
    allunique([_superrad_float_pair_bits(alpha, spin)
               for (alpha, spin) in frozen_lists.reference_coordinates]) ||
        throw(Step3Error(:INVALID_COLLISION_GUARD,
                         "frozen coordinate list contains duplicate Float64 bit pairs"))

    batch_records = NamedTuple[]
    seen_batch = Set{Tuple{UInt64,UInt64}}()
    for coordinate in batch
        (hasproperty(coordinate, :id) && hasproperty(coordinate, :alpha) &&
         hasproperty(coordinate, :spin)) ||
            throw(Step3Error(:INVALID_COMPARISON_COORDINATE,
                             "each guard coordinate must carry ID, alpha and spin"))
        bits = _superrad_float_pair_bits(coordinate.alpha, coordinate.spin)
        bits in frozen_bits &&
            throw(Step3Error(:SYNTHETIC_COORDINATE_COLLISION,
                             "synthetic coordinate matches a frozen reference pair"))
        bits in exclusion_bits &&
            throw(Step3Error(:SYNTHETIC_COORDINATE_COLLISION,
                             "synthetic coordinate matches a named exclusion"))
        bits in seen_batch &&
            throw(Step3Error(:INVALID_COMPARISON_COORDINATE,
                             "synthetic comparison batch contains duplicate bit pairs"))
        push!(seen_batch, bits)
        push!(batch_records, (id=String(coordinate.id),
                              alpha_bits=string(bits[1], base=16, pad=16),
                              spin_bits=string(bits[2], base=16, pad=16)))
    end

    public_spin_bits = UInt64[]
    for spin_text in public_spin_decimals
        spin = Float64(_superrad_decimal_rational(spin_text, "public sample spin"))
        isfinite(spin) && 0 < spin < 1 ||
            throw(Step3Error(:INVALID_COLLISION_GUARD,
                             "public sample spin is outside the finite physical domain"))
        push!(public_spin_bits, reinterpret(UInt64, spin))
    end
    spin_match_counts = NamedTuple[]
    for coordinate in batch
        spin_bits = reinterpret(UInt64, Float64(coordinate.spin))
        matches = count(==(spin_bits), public_spin_bits)
        matches == 0 ||
            throw(Step3Error(:SYNTHETIC_COORDINATE_COLLISION,
                             "synthetic batch spin matches a public/census sample spin"))
        push!(spin_match_counts, (id=String(coordinate.id),
                                  spin_bits=string(spin_bits, base=16, pad=16),
                                  public_match_count=matches))
    end
    body = (schema="cyax252-superrad-preentry-guard-v1",
            status="PASSED",
            frozen_identity_sha256=String(frozen_lists.identity_sha256),
            compressed_identity_sha256=String(frozen_lists.compressed_identity_sha256),
            frozen_reference_count=SUPERRAD_FROZEN_REFERENCE_COUNT,
            named_exclusion_count=SUPERRAD_NAMED_EXCLUSION_COUNT,
            public_sample_sha256=String(public_sample_sha256),
            public_sample_row_count=Int(public_row_count),
            batch_coordinates=batch_records,
            public_spin_match_counts=spin_match_counts)
    bytes = _canonical_json_bytes(body)
    return merge(body, (bytes=bytes, sha256=bytes2hex(SHA.sha256(bytes)),
                        manifest=body))
end

function _superrad_manifest_bytes(coordinates::AbstractVector, boundary_spin::Float64)
    lines = String["cyax252-superrad-validation-v1"]
    for coordinate in coordinates
        push!(lines, join((escape_field(coordinate.id), bitstring(coordinate.alpha),
                           bitstring(coordinate.spin), bitstring(coordinate.mu_eV),
                           bitstring(coordinate.rg_eV_inverse)), '\t'))
    end
    boundary = superrad_y(0.05, boundary_spin)
    for (label, alpha) in (("below", prevfloat(boundary.L)),
                           ("at", boundary.L), ("above", nextfloat(boundary.L)))
        point = superrad_y(alpha, boundary_spin)
        push!(lines, join(("boundary-y", label, bitstring(alpha),
                           bitstring(point.y), bitstring(point.L)), '\t'))
    end
    return Vector{UInt8}(codeunits(join(lines, "\n") * "\n"))
end

"""Freeze the Float64 bit patterns after an explicit exclusion preflight.

`collision_guard` must check all frozen reference coordinates, named exclusions,
and public/census identities. It runs before the manifest may be consumed by a
genuine evaluator.
"""
function superrad_validation_manifest(; collision_guard::Function)
    coordinates = superrad_validation_coordinates()
    collision_guard(coordinates) ||
        throw(Step3Error(:SYNTHETIC_COORDINATE_COLLISION,
                         "synthetic comparison batch intersects a frozen coordinate or exclusion"))
    ids = getfield.(coordinates, :id)
    allunique(ids) ||
        throw(Step3Error(:INVALID_COMPARISON_COORDINATE, "synthetic coordinate IDs are not unique"))
    pairs = [(coordinate.alpha, coordinate.spin) for coordinate in coordinates]
    allunique(pairs) ||
        throw(Step3Error(:INVALID_COMPARISON_COORDINATE, "synthetic coordinate pairs are not unique"))
    boundary_spin = Float64(sqrt(1.0 / 2.0))
    bytes = _superrad_manifest_bytes(coordinates, boundary_spin)
    return (coordinates=coordinates, bytes=bytes,
            sha256=bytes2hex(SHA.sha256(bytes)),
            boundary_y=Tuple(superrad_y(alpha, boundary_spin).y
                for alpha in (prevfloat(superrad_y(0.05, boundary_spin).L),
                              superrad_y(0.05, boundary_spin).L,
                              nextfloat(superrad_y(0.05, boundary_spin).L))))
end

"""Verify a session manifest is the exact predeclared synthetic coordinate batch."""
function verify_superrad_validation_manifest(manifest::NamedTuple)
    required = (:coordinates, :bytes, :sha256)
    all(key -> haskey(manifest, key), required) &&
        manifest.coordinates isa AbstractVector &&
        manifest.bytes isa AbstractVector{UInt8} ||
        throw(Step3Error(:MANIFEST_IDENTITY_MISMATCH,
                         "validation manifest is incomplete"))
    boundary_spin = Float64(sqrt(1.0 / 2.0))
    expected_coordinates = superrad_validation_coordinates()
    expected_bytes = _superrad_manifest_bytes(expected_coordinates, boundary_spin)
    observed_bytes = _superrad_manifest_bytes(manifest.coordinates, boundary_spin)
    observed_bytes == manifest.bytes &&
        bytes2hex(SHA.sha256(observed_bytes)) == manifest.sha256 &&
        observed_bytes == expected_bytes ||
        throw(Step3Error(:MANIFEST_IDENTITY_MISMATCH,
                         "validation manifest differs from the predeclared synthetic batch"))
    return (; coordinates=expected_coordinates, bytes=expected_bytes,
            sha256=bytes2hex(SHA.sha256(expected_bytes)))
end

const SUPERRAD_VALIDATION_OUTPUT_FIELDS =
    (:y, :L, :O, :I_r, :I_i, :r, :j, :omega_r_eV, :w_eV,
     :fit_real_eV, :fit_imaginary_eV, :map_operands, :fit_operands,
     :fit_valid, :branch, :status, :saturation_strip, :non_superradiant,
     :domain_status, :grid_domain, :y_map_intact,
     :expected_beyond_grid_nan, :observed_beyond_grid_nan)

function _superrad_validation_output(result)
    result isa NamedTuple && keys(result) == SUPERRAD_VALIDATION_OUTPUT_FIELDS ||
        throw(Step3Error(:COMPARISON_FIELD_MISMATCH,
                         "validation evaluators must report every frozen SuperRad field in order"))
    return result
end

function _superrad_json_safe(value)
    value === nothing && return nothing
    value isa Bool && return value
    value isa Symbol && return String(value)
    value isa AbstractString && return String(value)
    value isa BigFloat && return _s1_exact_text(value)
    value isa AbstractFloat && return bitstring(value)
    value isa Integer && return value
    value isa Rational && return (numerator=string(numerator(value)),
                                  denominator=string(denominator(value)))
    value isa Complex && return (real=_superrad_json_safe(real(value)),
                                 imag=_superrad_json_safe(imag(value)))
    value isa NamedTuple && return NamedTuple{keys(value)}(
        Tuple(_superrad_json_safe(getproperty(value, key)) for key in keys(value)))
    if value isa AbstractDict
        return Dict{String,Any}(String(key) => _superrad_json_safe(item)
                                for (key, item) in value)
    elseif value isa AbstractArray
        return (shape=Tuple(Int(dimension) for dimension in size(value)),
                linear_order="Julia column-major",
                values=[_superrad_json_safe(item) for item in vec(value)])
    elseif value isa Tuple
        return Tuple(_superrad_json_safe(item) for item in value)
    end
    throw(ArgumentError(string("unsupported frozen comparison value: ",
                               nameof(typeof(value)))))
end

function _superrad_comparison_stage_record(result::NamedTuple)
    comparisons = Tuple((
        coordinate=comparison.coordinate,
        input_bits=(alpha=bitstring(Float64(comparison.coordinate.alpha)),
                    spin=bitstring(Float64(comparison.coordinate.spin)),
                    mu_eV=bitstring(Float64(comparison.coordinate.mu_eV)),
                    rg_eV_inverse=bitstring(Float64(comparison.coordinate.rg_eV_inverse))),
        julia_values=comparison.values,
        reference_values=comparison.reference_values,
        julia_output_identities=comparison.julia_output_identities,
        reference_output_identities=comparison.reference_output_identities,
        julia_finite_mask=comparison.julia_finite_mask,
        reference_finite_mask=comparison.reference_finite_mask,
        relative_errors=comparison.relative_errors,
        s1_checks=comparison.s1_checks,
        boundary_split=comparison.boundary_split,
        failures=comparison.failures,
        status=comparison.status)
        for comparison in result.results)
    return _superrad_json_safe((
        schema="cyax252-superrad-comparison-record-v1",
        manifest_sha256=result.manifest_sha256,
        point_count=result.point_count,
        failure_count=result.failure_count,
        maximum_relative_errors=result.maximum_relative_errors,
        comparisons))
end

"""Validate a previously generated pure-Julia pre-entry guard record."""
function verify_superrad_preentry_guard_record(manifest::NamedTuple,
                                               guard_record::NamedTuple)
    verify_superrad_validation_manifest(manifest)
    required_guard_fields = (:schema, :status, :frozen_identity_sha256,
                             :compressed_identity_sha256,
                             :frozen_reference_count, :named_exclusion_count,
                             :public_sample_sha256, :public_sample_row_count,
                             :batch_coordinates, :public_spin_match_counts,
                             :manifest, :bytes, :sha256)
    all(key -> haskey(guard_record, key), required_guard_fields) &&
        guard_record.schema == "cyax252-superrad-preentry-guard-v1" &&
        guard_record.status == "PASSED" &&
        guard_record.frozen_identity_sha256 == FROZEN_IDENTITY_SHA256 &&
        guard_record.frozen_reference_count == SUPERRAD_FROZEN_REFERENCE_COUNT &&
        guard_record.named_exclusion_count == SUPERRAD_NAMED_EXCLUSION_COUNT &&
        guard_record.public_sample_sha256 == SUPERRAD_PUBLIC_SAMPLE_SHA256 &&
        guard_record.public_sample_row_count == SUPERRAD_PUBLIC_SAMPLE_ROW_COUNT ||
        throw(Step3Error(:SYNTHETIC_COORDINATE_COLLISION,
                         "pre-entry guard is missing, unverified, or differs from the frozen collision contract"))
    expected_guard_bytes = _canonical_json_bytes(guard_record.manifest)
    expected_guard_batch = [(id=String(coordinate.id),
        alpha_bits=string(reinterpret(UInt64, Float64(coordinate.alpha)), base=16, pad=16),
        spin_bits=string(reinterpret(UInt64, Float64(coordinate.spin)), base=16, pad=16))
        for coordinate in manifest.coordinates]
    expected_guard_bytes == guard_record.bytes &&
        bytes2hex(SHA.sha256(expected_guard_bytes)) == guard_record.sha256 &&
        guard_record.batch_coordinates == expected_guard_batch &&
        guard_record.manifest.batch_coordinates == expected_guard_batch &&
        guard_record.manifest.compressed_identity_sha256 ==
            guard_record.compressed_identity_sha256 &&
        length(guard_record.public_spin_match_counts) == length(manifest.coordinates) &&
        all(record -> record.public_match_count == 0,
            guard_record.public_spin_match_counts) ||
        throw(Step3Error(:MANIFEST_IDENTITY_MISMATCH,
                         "pre-entry guard record does not bind the declared synthetic batch"))
    return guard_record
end

function _compare_value(key::Symbol, x, y, relative_tolerance::Float64, errors)
    if x isa Bool || y isa Bool
        return x isa Bool && y isa Bool && x == y ? nothing :
            (field=key, category=:COMPARISON_LABEL_MISMATCH)
    end
    if x isa Real && y isa Real
        left, right = Float64(x), Float64(y)
        (isnan(left) == isnan(right) && isfinite(left) == isfinite(right)) ||
            return (field=key, category=:FINITE_MASK_MISMATCH)
        (isfinite(left) || isnan(left)) ||
            return (field=key, category=:UNEXPECTED_INFINITY)
        if isfinite(left)
            if iszero(left) && iszero(right)
                return nothing
            end
            signbit(left) == signbit(right) ||
                return (field=key, category=:SIGN_MISMATCH)
            if !iszero(left) || !iszero(right)
                error = abs(left - right) / max(abs(left), abs(right))
                errors[key] = error
                error <= relative_tolerance ||
                    return (field=key, category=:VALUE_MISMATCH)
            end
        end
        return nothing
    end
    return isequal(x, y) ? nothing :
        (field=key, category=:COMPARISON_LABEL_MISMATCH)
end

function _superrad_call_record(evaluator::Function, coordinate, side::Symbol)
    try
        value = evaluator(coordinate)
        value isa NamedTuple ||
            return (value=nothing, failure=(category=:INVALID_COMPARISON_RESULT,
                                             detail="callback did not return a named tuple"))
        return (value=value, failure=nothing)
    catch err
        return (value=nothing,
                failure=(category=side === :reference ? :REFERENCE_UNAVAILABLE :
                                                            :JULIA_UNAVAILABLE,
                         detail=string(nameof(typeof(err)), ": ", sprint(showerror, err))))
    end
end

_superrad_relation_to_hull(y::Real) = y < 1 ? :below : y == 1 ? :at : :above

_s1_exact_text(value::BigFloat) = rational_text(_exact_bigfloat(value, 512))
_s1_abs(value::Real) = abs(BigFloat(value))
_s1_abs(value::Complex) = hypot(BigFloat(real(value)), BigFloat(imag(value)))

function _s1_metric!(name::Symbol, left, right, bound::BigFloat,
                     errors::Dict{Symbol,Float64}, failures::Vector{NamedTuple})
    if isnothing(left) && isnothing(right)
        return (field=name, status=:NOT_APPLICABLE,
                left=nothing, right=nothing, absolute_error=nothing,
                bound=_s1_exact_text(bound))
    elseif isnothing(left) || isnothing(right)
        push!(failures, (field=name, category=:INTERMEDIATE_MASK_MISMATCH,
                         detail="one implementation omitted a required comparison operand"))
        return (field=name, status=:MASK_MISMATCH,
                left=_superrad_value_identity(left),
                right=_superrad_value_identity(right), absolute_error=nothing,
                bound=_s1_exact_text(bound))
    elseif !(left isa Real && right isa Real)
        push!(failures, (field=name, category=:INVALID_COMPARISON_RESULT,
                         detail="S-1 numerical comparisons require real binary64 operands"))
        return (field=name, status=:INVALID_OPERAND,
                left=_superrad_value_identity(left),
                right=_superrad_value_identity(right), absolute_error=nothing,
                bound=_s1_exact_text(bound))
    end
    left_nan, right_nan = isnan(left), isnan(right)
    if left_nan || right_nan
        category = left_nan == right_nan ? :UNEXPECTED_JOINT_NAN :
                                           :FINITE_MASK_MISMATCH
        detail = left_nan == right_nan ?
            "NaN is not an authorized value for this S-1 operand" :
            "only one implementation returned NaN"
        push!(failures, (field=name, category, detail))
        return (field=name, status=category,
                left=_superrad_value_identity(left),
                right=_superrad_value_identity(right), absolute_error=nothing,
                bound=_s1_exact_text(bound))
    end
    if !isfinite(left) || !isfinite(right)
        push!(failures, (field=name, category=:UNEXPECTED_INFINITY,
                         detail="S-1 operands must be finite or jointly expected NaN"))
        return (field=name, status=:NONFINITE,
                left=_superrad_value_identity(left),
                right=_superrad_value_identity(right), absolute_error=nothing,
                bound=_s1_exact_text(bound))
    end
    first_failure = length(failures)
    if iszero(left) != iszero(right)
        push!(failures, (field=name, category=:ZERO_MISMATCH,
                         detail="S-1 requires exact zero agreement"))
    elseif !iszero(left) && signbit(left) != signbit(right)
        push!(failures, (field=name, category=:SIGN_MISMATCH,
                         detail="S-1 requires exact sign agreement"))
    end
    left_big, right_big = BigFloat(left), BigFloat(right)
    difference = abs(left_big - right_big)
    passed = difference <= bound
    scale = max(abs(left_big), abs(right_big))
    errors[name] = iszero(scale) ? 0.0 : Float64(difference / scale)
    if !passed
        push!(failures, (field=name, category=:VALUE_MISMATCH,
                         detail="S-1 operand difference exceeds its recorded bound"))
    end
    categorical_passed = length(failures) == first_failure
    return (field=name, status=passed && categorical_passed ? :PASSED : :FAILED,
            left=_superrad_value_identity(left),
            right=_superrad_value_identity(right),
            absolute_error=_s1_exact_text(difference),
            bound=_s1_exact_text(bound),
            categorical_status=categorical_passed ? :PASSED : :FAILED)
end

function _s1_relative_metric!(name::Symbol, left, right,
                              errors::Dict{Symbol,Float64},
                              failures::Vector{NamedTuple})
    if left isa Real && right isa Real && isfinite(left) && isfinite(right)
        u = BigFloat(32) * BigFloat(eps(Float64))
        return _s1_metric!(name, left, right,
                           u * max(abs(BigFloat(left)), abs(BigFloat(right))),
                           errors, failures)
    end
    return _s1_metric!(name, left, right, BigFloat(0), errors, failures)
end

function _s1_map_checks!(julia_values::NamedTuple, reference_values::NamedTuple,
                         coordinate, errors, failures)
    checks = NamedTuple[]
    map_j, map_r = julia_values.map_operands, reference_values.map_operands
    (map_j isa NamedTuple && map_r isa NamedTuple &&
     all(key -> haskey(map_j, key) && haskey(map_r, key), (:A, :B, :D))) || begin
        push!(failures, (field=:map_operands, category=:MISSING_MAP_OPERANDS,
                         detail="S-1 requires the published map A, B, and D operands"))
        return checks
    end
    A, B, D = map_r.A, map_r.B, map_r.D
    if !(all(isfinite, (real(A), imag(A), real(B), imag(B), real(D), imag(D))) &&
         !iszero(D))
        push!(failures, (field=:map_operands, category=:INVALID_MAP_OPERANDS,
                         detail="S-1 map scale operands must be finite and D nonzero"))
        return checks
    end
    u = BigFloat(32) * BigFloat(eps(Float64))
    scale = (_s1_abs(A) + _s1_abs(B)) / _s1_abs(D)
    l_bound = u * scale
    push!(checks, _s1_metric!(:L, julia_values.L, reference_values.L,
                              l_bound, errors, failures))
    d = abs(BigFloat(reference_values.L) - BigFloat(0.05))
    if !isfinite(d) || d <= l_bound
        push!(failures, (field=:y, category=:MAP_CONDITIONING_UNAVAILABLE,
                         detail="|L-0.05| must exceed u*S_L"))
        return checks
    end
    y_bound = abs(BigFloat(reference_values.y)) *
              (u + (1 + u) * u * scale / (d - l_bound))
    if coordinate.alpha == 0.05 &&
       (julia_values.y != 0.0 || reference_values.y != 0.0)
        push!(failures, (field=:y, category=:ALPHA_SWITCH_Y_MISMATCH,
                         detail="alpha=0.05 requires exact y=0 on both implementations"))
    end
    push!(checks, _s1_metric!(:y, julia_values.y, reference_values.y,
                              y_bound, errors, failures))
    push!(checks, (field=:S_L, status=:RECORDED,
                   value=_s1_exact_text(scale), bound=_s1_exact_text(l_bound),
                   map_julia_operands=_superrad_value_identity(map_j),
                   map_published_operands=_superrad_value_identity(map_r),
                   map_operand_source="published map evaluated by Julia"))
    return checks
end

function _s1_local_boundary_check!(values::NamedTuple, relation::Symbol,
                                   side::Symbol,
                                   expected_outside::Union{Nothing,Bool},
                                   failures, checks)
    is_grid = values.grid_domain && values.y_map_intact && values.branch === :grid
    finite_grid = all(value -> value isa Real && isfinite(value),
        (values.I_r, values.I_i, values.r, values.j,
         values.omega_r_eV, values.w_eV))
    observed_outside = values.observed_beyond_grid_nan
    mask = (I_r=values.I_r isa Real && isfinite(values.I_r),
            I_i=values.I_i isa Real && isfinite(values.I_i),
            r=values.r isa Real && isfinite(values.r),
            j=values.j isa Real && isfinite(values.j),
            omega_r_eV=values.omega_r_eV isa Real && isfinite(values.omega_r_eV),
            w_eV=values.w_eV isa Real && isfinite(values.w_eV))
    if isnothing(expected_outside)
        push!(failures, (field=:local_boundary_decision,
                         category=:MISSING_BOUNDARY_EXPECTATION,
                         detail="the reference boundary expectation was not derived by the Julia locator"))
    end
    correct = is_grid && !isnothing(expected_outside) && if expected_outside
        relation === :above && values.status === :NON_SUPERRADIANT &&
        values.non_superradiant &&
        observed_outside === true && values.I_r isa Real &&
        values.I_i isa Real && isnan(values.I_r) && isnan(values.I_i) &&
        isnothing(values.r) && isnothing(values.j) &&
        isnothing(values.omega_r_eV) && isnothing(values.w_eV) &&
        isnothing(values.saturation_strip) &&
        values.domain_status === :outside_y_gt_one
    else
        values.status === :FINITE && !values.non_superradiant &&
        observed_outside === false && finite_grid &&
        values.saturation_strip isa Bool &&
        values.domain_status === :inside_grid
    end
    push!(checks, (field=:local_boundary_decision, side,
                   relation, locator_expected_nan=expected_outside,
                   observed_beyond_grid_nan=observed_outside,
                   expected=isnothing(expected_outside) ? :UNAVAILABLE :
                       expected_outside ? :NON_SUPERRADIANT : :FINITE,
                   observed=values.status, finite_grid, finite_mask=mask,
                   saturation_strip=values.saturation_strip,
                   status=correct ? :PASSED : :FAILED))
    correct || push!(failures,
        (field=:local_boundary_decision, category=:BOUNDARY_LOCAL_DECISION_MISMATCH,
         detail="boundary control did not follow the local closed-domain/hull rule"))
    return correct
end

function _s1_fit_growth_bound(fit_j::NamedTuple, fit_r::NamedTuple)
    u = BigFloat(32) * BigFloat(eps(Float64))
    b = u / (1 - u)
    delta_r = BigFloat(fit_r.O) - BigFloat(fit_r.r_fit)
    iszero(delta_r) && return nothing
    p_r = BigFloat(fit_r.j_fit) / delta_r
    jfit, rfit = BigFloat(fit_j.j_fit), BigFloat(fit_r.j_fit)
    return b * abs(p_r) * abs(delta_r) +
           (1 + b) * abs(p_r) * b *
               (abs(BigFloat(fit_r.O)) + abs(BigFloat(fit_r.r_fit))) +
           u * max(abs(jfit), abs(rfit))
end

function _s1_default_fit_dispatch_checks!(julia_values::NamedTuple,
                                          reference_values::NamedTuple,
                                          coordinate, errors, failures)
    checks = NamedTuple[]
    (julia_values.branch === :fit && reference_values.branch === :fit) ||
        return checks
    fit_valid_agrees = julia_values.fit_valid == reference_values.fit_valid
    push!(checks, (field=:fit_valid_observed,
                   julia=julia_values.fit_valid,
                   reference=reference_values.fit_valid,
                   status=fit_valid_agrees ? :PASSED : :FAILED))
    fit_valid_agrees || return checks
    if !reference_values.fit_valid
        push!(checks, (field=:default_fit_dispatch, status=:NOT_APPLICABLE,
                       reason=:reference_fit_validity_false,
                       observed_validity=reference_values.fit_valid))
        return checks
    end
    fit_j, fit_r = julia_values.fit_operands, reference_values.fit_operands
    (fit_j isa NamedTuple && fit_r isa NamedTuple) || begin
        push!(failures, (field=:default_fit_dispatch,
                         category=:MISSING_FIT_OPERANDS,
                         detail="fit-valid default dispatch requires frozen fit operands"))
        push!(checks, (field=:default_fit_dispatch, status=:INVALID_OPERANDS))
        return checks
    end
    dispatch_fields = (:r, :j, :omega_r_eV, :w_eV)
    julia_masks = NamedTuple{dispatch_fields}(Tuple(
        getproperty(julia_values, field) isa Real &&
        isfinite(getproperty(julia_values, field)) for field in dispatch_fields))
    reference_masks = NamedTuple{dispatch_fields}(Tuple(
        getproperty(reference_values, field) isa Real &&
        isfinite(getproperty(reference_values, field)) for field in dispatch_fields))
    if julia_masks != reference_masks
        push!(failures, (field=:default_fit_dispatch,
                         category=:INTERMEDIATE_MASK_MISMATCH,
                         detail="fit-valid default dispatch finite masks differ"))
        push!(checks, (field=:default_fit_dispatch,
                       status=:INTERMEDIATE_MASK_MISMATCH,
                       julia_finite_mask=julia_masks,
                       reference_finite_mask=reference_masks))
        return checks
    elseif !all(values(julia_masks))
        push!(checks, (field=:default_fit_dispatch,
                       status=:NOT_APPLICABLE,
                       reason=:jointly_unresolved_intermediates,
                       julia_finite_mask=julia_masks,
                       reference_finite_mask=reference_masks))
        return checks
    end
    growth_bound = _s1_fit_growth_bound(fit_j, fit_r)
    isnothing(growth_bound) && begin
        push!(failures, (field=:default_fit_dispatch,
                         category=:FIT_ZERO_DIFFERENCE_MISMATCH,
                         detail="default fit growth bound requires nonzero reference O-r"))
        push!(checks, (field=:default_fit_dispatch, status=:INVALID_REFERENCE_BOUND))
        return checks
    end
    rg = BigFloat(coordinate.rg_eV_inverse)
    u = BigFloat(32) * BigFloat(eps(Float64))
    r_bound = u * max(abs(BigFloat(julia_values.r)),
                      abs(BigFloat(reference_values.r)))
    omega_r_bound = r_bound / rg + u * max(
        abs(BigFloat(julia_values.omega_r_eV)),
        abs(BigFloat(reference_values.omega_r_eV)))
    w_bound = growth_bound / rg + u * max(
        abs(BigFloat(julia_values.w_eV)), abs(BigFloat(reference_values.w_eV)))
    push!(checks, _s1_metric!(:dispatch_r, julia_values.r,
        reference_values.r, r_bound, errors, failures))
    push!(checks, _s1_metric!(:dispatch_j, julia_values.j,
        reference_values.j, growth_bound, errors, failures))
    push!(checks, _s1_metric!(:dispatch_omega_r_eV, julia_values.omega_r_eV,
        reference_values.omega_r_eV, omega_r_bound, errors, failures))
    push!(checks, _s1_metric!(:dispatch_w_eV, julia_values.w_eV,
        reference_values.w_eV, w_bound, errors, failures))
    push!(checks, (field=:default_fit_growth_bound_operands, status=:RECORDED,
        growth_bound=_s1_exact_text(growth_bound),
        omega_r_bound=_s1_exact_text(omega_r_bound),
        w_eV_bound=_s1_exact_text(w_bound),
        fit_valid_observed=reference_values.fit_valid,
        rg_eV_inverse=_superrad_value_identity(coordinate.rg_eV_inverse)))
    return checks
end

function _s1_fit_checks!(julia_values::NamedTuple, reference_values::NamedTuple,
                         coordinate, errors, failures)
    checks = NamedTuple[]
    julia_values.fit_valid == reference_values.fit_valid || begin
        push!(failures, (field=:fit_valid, category=:COMPARISON_LABEL_MISMATCH,
                         detail="fit-valid masks differ"))
        return checks
    end
    julia_values.fit_valid || return checks
    fit_j, fit_r = julia_values.fit_operands, reference_values.fit_operands
    (fit_j isa NamedTuple && fit_r isa NamedTuple &&
     all(key -> haskey(fit_j, key) && haskey(fit_r, key),
         (:O, :r_fit, :j_fit, :P, :B, :g, :alpha9))) || begin
        push!(failures, (field=:fit_operands, category=:MISSING_FIT_OPERANDS,
                         detail="S-1 fit comparison requires O, r_fit, j_fit, P, B, g, and alpha^9"))
        return checks
    end
    u = BigFloat(32) * BigFloat(eps(Float64))
    push!(checks, _s1_relative_metric!(:fit_r, fit_j.r_fit, fit_r.r_fit,
                                       errors, failures))
    push!(checks, _s1_relative_metric!(:fit_O, fit_j.O, fit_r.O,
                                       errors, failures))
    delta_j = BigFloat(fit_j.O) - BigFloat(fit_j.r_fit)
    delta_r = BigFloat(fit_r.O) - BigFloat(fit_r.r_fit)
    jfit, rfit = BigFloat(fit_j.j_fit), BigFloat(fit_r.j_fit)
    if iszero(delta_j) != iszero(delta_r)
        push!(failures, (field=:fit_j, category=:FIT_ZERO_DIFFERENCE_MISMATCH,
                         detail="fit O-r zero status differs"))
        return checks
    elseif iszero(delta_j)
        (iszero(jfit) && iszero(rfit)) ||
            push!(failures, (field=:fit_j, category=:FIT_ZERO_OUTPUT_MISMATCH,
                             detail="zero fit differences require exact zero growth outputs"))
        push!(checks, (field=:fit_P_reconstructed, status=:NOT_APPLICABLE,
                       reason=:identical_zero_difference))
        return checks
    end
    p_j, p_r = jfit / delta_j, rfit / delta_r
    push!(checks, _s1_relative_metric!(:fit_P_reconstructed, p_j, p_r,
                                       errors, failures))
    bound = _s1_fit_growth_bound(fit_j, fit_r)
    push!(checks, _s1_metric!(:fit_j, fit_j.j_fit, fit_r.j_fit,
                              bound, errors, failures))
    push!(checks, _s1_relative_metric!(:fit_real_eV,
        julia_values.fit_real_eV, reference_values.fit_real_eV,
        errors, failures))
    rg = BigFloat(coordinate.rg_eV_inverse)
    u = BigFloat(32) * BigFloat(eps(Float64))
    fit_imaginary_eV_bound = bound / rg + u * max(
        abs(BigFloat(julia_values.fit_imaginary_eV)),
        abs(BigFloat(reference_values.fit_imaginary_eV)))
    push!(checks, _s1_metric!(:fit_imaginary_eV,
        julia_values.fit_imaginary_eV, reference_values.fit_imaginary_eV,
        fit_imaginary_eV_bound, errors, failures))
    push!(checks, (field=:fit_bound_operands, status=:RECORDED,
        left=(O=_superrad_value_identity(fit_j.O),
              r_fit=_superrad_value_identity(fit_j.r_fit),
              j_fit=_superrad_value_identity(fit_j.j_fit),
              P=_superrad_value_identity(fit_j.P),
              B=_superrad_value_identity(fit_j.B),
              g=_superrad_value_identity(fit_j.g),
              alpha9=_superrad_value_identity(fit_j.alpha9)),
        right=(O=_superrad_value_identity(fit_r.O),
               r_fit=_superrad_value_identity(fit_r.r_fit),
               j_fit=_superrad_value_identity(fit_r.j_fit),
               P=_superrad_value_identity(fit_r.P),
               B=_superrad_value_identity(fit_r.B),
               g=_superrad_value_identity(fit_r.g),
               alpha9=_superrad_value_identity(fit_r.alpha9)),
        reconstructed_P=(_s1_exact_text(p_j), _s1_exact_text(p_r)),
        growth_bound=_s1_exact_text(bound),
        imaginary_eV_growth_bound=_s1_exact_text(fit_imaginary_eV_bound),
        rg_eV_inverse=_superrad_value_identity(coordinate.rg_eV_inverse)))
    return checks
end

function _s1_compare_outputs(julia_values::NamedTuple,
                             reference_values::NamedTuple,
                             coordinate, errors::Dict{Symbol,Float64})
    failures = NamedTuple[]
    checks = NamedTuple[]
    map_failure_start = length(failures)
    append!(checks, _s1_map_checks!(julia_values, reference_values,
                                    coordinate, errors, failures))
    map_checks_passed = length(failures) == map_failure_start
    relation_j = _superrad_relation_to_hull(julia_values.y)
    relation_r = _superrad_relation_to_hull(reference_values.y)
    boundary_control = startswith(String(coordinate.id), "map-boundary-")
    split_candidate = boundary_control && relation_j != relation_r
    split_crosses_outside = split_candidate &&
        (relation_j === :above || relation_r === :above)
    local_j, local_r = true, true
    if boundary_control
        local_j = _s1_local_boundary_check!(julia_values, relation_j,
            :julia, julia_values.expected_beyond_grid_nan, failures, checks)
        local_r = _s1_local_boundary_check!(reference_values, relation_r,
            :reference, reference_values.expected_beyond_grid_nan,
            failures, checks)
    end
    if !split_crosses_outside && julia_values.branch != reference_values.branch
        push!(failures, (field=:branch, category=:COMPARISON_LABEL_MISMATCH,
                         detail="dispatch branches differ at the common binary64 input"))
    end
    if julia_values.fit_valid != reference_values.fit_valid
        push!(failures, (field=:fit_valid, category=:COMPARISON_LABEL_MISMATCH,
                         detail="forced-fit validity differs at the common input"))
    end
    push!(checks, _s1_relative_metric!(:O, julia_values.O,
        reference_values.O, errors, failures))
    if split_crosses_outside
        push!(checks, (field=:r, status=:NOT_APPLICABLE,
                       reason=:different_y_regimes,
                       relations=(relation_j, relation_r)))
    else
        push!(checks, _s1_relative_metric!(:r, julia_values.r,
            reference_values.r, errors, failures))
    end

    both_closed = julia_values.expected_beyond_grid_nan === false &&
                  reference_values.expected_beyond_grid_nan === false
    grid_values_applicable = !split_crosses_outside &&
                             julia_values.branch === :grid &&
                             reference_values.branch === :grid && both_closed
    if grid_values_applicable
        finite_grid_operands = all(value -> value isa Real && isfinite(value),
            (julia_values.I_r, julia_values.I_i, reference_values.I_r,
             reference_values.I_i, julia_values.r, reference_values.r,
             julia_values.j, reference_values.j,
             julia_values.omega_r_eV, reference_values.omega_r_eV,
             julia_values.w_eV, reference_values.w_eV))
        if !finite_grid_operands
            push!(failures, (field=:grid_intermediates,
                category=:UNEXPECTED_GRID_INTERMEDIATE_MASK,
                detail="closed-domain dispatched grid outputs require finite intermediates and outputs"))
            push!(checks, (field=:grid_intermediates, status=:INVALID_MASK))
        else
            push!(checks, _s1_relative_metric!(:I_r, julia_values.I_r,
                reference_values.I_r, errors, failures))
            push!(checks, _s1_relative_metric!(:I_i, julia_values.I_i,
                reference_values.I_i, errors, failures))
            u = BigFloat(32) * BigFloat(eps(Float64))
            b = u / (1 - u)
            ri, rr = BigFloat(reference_values.I_i), BigFloat(reference_values.r)
            oi = BigFloat(reference_values.O)
            bi = b * abs(ri)
            bd = b * (abs(oi) + abs(rr))
            d0 = oi - rr
            bound_j = exp(ri) * (expm1(bi) * abs(d0) + exp(bi) * bd) +
                      u * max(abs(BigFloat(julia_values.j)),
                              abs(BigFloat(reference_values.j)))
            push!(checks, _s1_metric!(:j, julia_values.j, reference_values.j,
                                      bound_j, errors, failures))
            rg = BigFloat(coordinate.rg_eV_inverse)
            r_bound = u * max(abs(BigFloat(julia_values.r)),
                              abs(BigFloat(reference_values.r)))
            omega_r_bound = r_bound / rg + u * max(
                abs(BigFloat(julia_values.omega_r_eV)),
                abs(BigFloat(reference_values.omega_r_eV)))
            push!(checks, _s1_metric!(:omega_r_eV, julia_values.omega_r_eV,
                reference_values.omega_r_eV, omega_r_bound, errors, failures))
            push!(checks, _s1_metric!(:w_eV, julia_values.w_eV,
                reference_values.w_eV,
                bound_j / rg + u * max(abs(BigFloat(julia_values.w_eV)),
                                       abs(BigFloat(reference_values.w_eV))),
                errors, failures))
            push!(checks, (field=:grid_growth_bound_operands, status=:RECORDED,
                I_i=(_superrad_value_identity(julia_values.I_i),
                     _superrad_value_identity(reference_values.I_i)),
                O=(_superrad_value_identity(julia_values.O),
                   _superrad_value_identity(reference_values.O)),
                r=(_superrad_value_identity(julia_values.r),
                   _superrad_value_identity(reference_values.r)),
                j=(_superrad_value_identity(julia_values.j),
                   _superrad_value_identity(reference_values.j)),
                B_i=_s1_exact_text(bi), B_d=_s1_exact_text(bd),
                growth_bound=_s1_exact_text(bound_j),
                rg_eV_inverse=_superrad_value_identity(coordinate.rg_eV_inverse)))
        end
    elseif julia_values.branch === :grid && reference_values.branch === :grid
        push!(checks, (field=:grid_intermediates, status=:NOT_APPLICABLE,
                       reason=split_crosses_outside ? :different_y_regimes :
                              :queries_outside_closed_domain,
                       relations=(relation_j, relation_r)))
    end

    if !split_crosses_outside
        for field in (:status, :saturation_strip, :non_superradiant,
                      :domain_status, :grid_domain, :y_map_intact,
                      :expected_beyond_grid_nan, :observed_beyond_grid_nan)
            isequal(getproperty(julia_values, field),
                    getproperty(reference_values, field)) ||
                push!(failures, (field, category=:COMPARISON_LABEL_MISMATCH,
                                 detail=string(field, " classification differs")))
        end
    end
    if boundary_control
        split_recorded = split_candidate && map_checks_passed && local_j && local_r
        push!(checks, (field=:boundary_split,
            status=split_recorded ? :RECORDED :
                   split_candidate ? :REJECTED : :NO_SPLIT,
            candidate_split=split_candidate, split=split_recorded,
            relation_julia=relation_j, relation_reference=relation_r,
            locator_nan=(julia_values.expected_beyond_grid_nan,
                         reference_values.expected_beyond_grid_nan),
            observed_nan=(julia_values.observed_beyond_grid_nan,
                          reference_values.observed_beyond_grid_nan),
            map_checks_passed,
            local_checks_passed=(local_j, local_r),
            local_statuses=(julia_values.status, reference_values.status),
            grid_cross_comparison=grid_values_applicable ? :APPLICABLE : :INAPPLICABLE,
            dependent_categorical_comparisons=
                split_crosses_outside ? :INAPPLICABLE : :APPLICABLE,
            fit_valid_comparison=:APPLICABLE,
            reason=split_crosses_outside ? :different_y_regimes :
                   split_candidate ? :closed_domain_split : :same_y_regime))
    end
    append!(checks, _s1_fit_checks!(julia_values, reference_values,
                                    coordinate, errors, failures))
    append!(checks, _s1_default_fit_dispatch_checks!(
        julia_values, reference_values, coordinate, errors, failures))
    boundary_record = boundary_control ?
        (split=(split_candidate && map_checks_passed && local_j && local_r),
         candidate_split=split_candidate,
         split_crosses_outside,
         map_checks_passed,
         relation_julia=relation_j, relation_reference=relation_r,
         local_checks_passed=(local_j, local_r),
         julia_status=julia_values.status, reference_status=reference_values.status,
         locator_nan=(julia_values.expected_beyond_grid_nan,
                      reference_values.expected_beyond_grid_nan),
         observed_nan=(julia_values.observed_beyond_grid_nan,
                      reference_values.observed_beyond_grid_nan),
         grid_cross_comparison=grid_values_applicable ? :APPLICABLE : :INAPPLICABLE) : nothing
    return (failures=failures, checks=Tuple(checks), boundary_split=boundary_record)
end

_superrad_value_identity(value::BigFloat) = _s1_exact_text(value)
_superrad_value_identity(value::AbstractFloat) = bitstring(value)
_superrad_value_identity(value::Complex) =
    (real=_superrad_value_identity(real(value)),
     imag=_superrad_value_identity(imag(value)))
_superrad_value_identity(value::NamedTuple) =
    NamedTuple{keys(value)}(Tuple(_superrad_value_identity(item) for item in value))
_superrad_value_identity(value::Tuple) =
    Tuple(_superrad_value_identity(item) for item in value)
_superrad_value_identity(value) = value

_superrad_field_identities(values::NamedTuple) =
    NamedTuple{keys(values)}(Tuple(_superrad_value_identity(value) for value in values))

_superrad_value_mask(value::Complex) =
    (real=isfinite(real(value)), imag=isfinite(imag(value)))
_superrad_value_mask(value::NamedTuple) =
    NamedTuple{keys(value)}(Tuple(_superrad_value_mask(item) for item in value))
_superrad_value_mask(value::Tuple) =
    Tuple(_superrad_value_mask(item) for item in value)
_superrad_value_mask(value::Real) = isfinite(value)
_superrad_value_mask(value) = nothing

_superrad_field_mask(values::NamedTuple) =
    NamedTuple{keys(values)}(Tuple(value isa Bool ? nothing :
                                   _superrad_value_mask(value) for value in values))

"""Compare every declared point, retaining per-field mismatches and unavailable calls."""
function compare_superrad_batch(coordinates::AbstractVector,
                               julia_evaluator::Function,
                               reference_evaluator::Function;
                               collision_guard::Function,
                               reference_boundary_expectation::Union{Nothing,Function}=nothing,
                               record_comparison_start::Function=(record -> nothing),
                               record_boundary_expectation::Function=(record -> nothing),
                               record_point::Function=(record -> nothing),
                               relative_tolerance::Float64=SUPERRAD_RELATIVE_TOLERANCE)
    relative_tolerance == SUPERRAD_RELATIVE_TOLERANCE ||
        throw(Step3Error(:TOLERANCE_MISMATCH,
                         "SuperRad reproduction tolerance is frozen at 32 Float64 epsilons"))
    collision_guard(coordinates) ||
        throw(Step3Error(:SYNTHETIC_COORDINATE_COLLISION,
                         "batch intersects a frozen coordinate or exclusion"))
    results = NamedTuple[]
    maximum_relative_errors = Dict{Symbol,Float64}()
    failure_count = 0
    if !isempty(coordinates)
        coordinate = first(coordinates)
        input_fields = filter(field -> field in keys(coordinate),
            (:alpha, :spin, :mu_eV, :rg_eV_inverse))
        record_comparison_start((point_count=length(coordinates),
            first_coordinate=coordinate,
            first_input_bits=Tuple((field=String(field),
                bits=bitstring(Float64(getproperty(coordinate, field))))
                for field in input_fields)))
    end
    for (point_index, coordinate) in enumerate(coordinates)
        julia_call = _superrad_call_record(julia_evaluator, coordinate, :julia)
        reference_call = _superrad_call_record(reference_evaluator, coordinate, :reference)
        j, r = julia_call.value, reference_call.value
        record_point(_superrad_json_safe((;
            point_index, point_count=length(coordinates),
            coordinate,
            julia=(value=j, failure=julia_call.failure),
            reference=(value=r, failure=reference_call.failure))))
        errors = Dict{Symbol,Float64}()
        failures = NamedTuple[]
        s1_checks = ()
        boundary_split = nothing
        if !isnothing(julia_call.failure)
            push!(failures, merge((side=:julia,), julia_call.failure))
        end
        if !isnothing(reference_call.failure)
            push!(failures, merge((side=:reference,), reference_call.failure))
        end
        if !isnothing(j) && !isnothing(r)
            try
                if keys(j) != keys(r)
                    push!(failures, (side=:comparison,
                                     category=:COMPARISON_FIELD_MISMATCH,
                                     detail="callback field keys or order differ"))
                elseif keys(j) == SUPERRAD_VALIDATION_OUTPUT_FIELDS
                    if startswith(String(coordinate.id), "map-boundary-")
                        expected = isnothing(reference_boundary_expectation) ? nothing :
                            reference_boundary_expectation(coordinate, r)
                        (expected isa Bool || isnothing(expected)) ||
                            throw(Step3Error(:MISSING_BOUNDARY_EXPECTATION,
                                "Julia locator callback must return a Bool expectation"))
                        record_boundary_expectation(_superrad_json_safe((;
                            point_index, coordinate, reference_y=r.y,
                            expected_beyond_grid_nan=expected)))
                        r = merge(r, (expected_beyond_grid_nan=expected,))
                    end
                    comparison = setprecision(BigFloat, 256) do
                        _s1_compare_outputs(j, r, coordinate, errors)
                    end
                    append!(failures, (merge((side=:comparison,), failure)
                                       for failure in comparison.failures))
                    s1_checks = comparison.checks
                    boundary_split = comparison.boundary_split
                else
                    for key in keys(j)
                        field_error = _compare_value(key, j[key], r[key],
                                                     relative_tolerance, errors)
                        isnothing(field_error) || push!(failures,
                            (side=:comparison, category=field_error.category,
                             field=key,
                             detail=string("field ", key,
                                           " failed ", field_error.category)))
                    end
                end
            catch err
                push!(failures, (side=:comparison,
                    category=:COMPARISON_EXCEPTION,
                    detail=string(nameof(typeof(err)), ": ", sprint(showerror, err))))
                s1_checks = ((field=:comparison, status=:EXCEPTION,
                              exception=String(nameof(typeof(err)))),)
            end
        end
        for (field, error) in errors
            maximum_relative_errors[field] =
                max(get(maximum_relative_errors, field, 0.0), error)
        end
        failure_count += length(failures)
        push!(results, (
            coordinate=coordinate,
            values=j,
            reference_values=r,
            julia_output_identities=isnothing(j) ? nothing : _superrad_field_identities(j),
            reference_output_identities=isnothing(r) ? nothing : _superrad_field_identities(r),
            julia_finite_mask=isnothing(j) ? nothing : _superrad_field_mask(j),
            reference_finite_mask=isnothing(r) ? nothing : _superrad_field_mask(r),
            relative_errors=errors,
            s1_checks,
            boundary_split,
            failures=Tuple(failures),
            status=isempty(failures) ? :COMPARED : :UNAVAILABLE_OR_MISMATCH))
    end
    return (results=results, maximum_relative_errors=maximum_relative_errors,
            failure_count, point_count=length(coordinates))
end

function compare_superrad_manifest(manifest::NamedTuple,
                                   julia_evaluator::Function,
                                   reference_evaluator::Function;
                                   collision_guard::Function,
                                   reference_boundary_expectation::Union{Nothing,Function}=nothing,
                                   record_comparison_start::Function=(record -> nothing),
                                   record_boundary_expectation::Function=(record -> nothing),
                                   record_point::Function=(record -> nothing),
                                   relative_tolerance::Float64=SUPERRAD_RELATIVE_TOLERANCE)
    expected = _superrad_manifest_bytes(manifest.coordinates, Float64(sqrt(1.0 / 2.0)))
    expected == manifest.bytes && bytes2hex(SHA.sha256(expected)) == manifest.sha256 ||
        throw(Step3Error(:MANIFEST_IDENTITY_MISMATCH,
                         "comparison manifest differs from its frozen bytes"))
    comparison = compare_superrad_batch(manifest.coordinates, julia_evaluator,
                                        reference_evaluator; collision_guard,
                                        reference_boundary_expectation,
                                        record_comparison_start,
                                        record_boundary_expectation,
                                        record_point,
                                        relative_tolerance)
    return merge(comparison, (manifest_sha256=manifest.sha256,))
end

"""Run the frozen session workflow through injected runtime adapters.

This orchestration layer has no PyCall dependency. The optional PyCall harness
provides the preflight, instance check, live identity, and geometry preparation
callbacks; tests can exercise the complete ordering and comparison behavior
with synthetic stubs.
"""
mutable struct SuperRadSessionStageRecorder
    records::Vector{NamedTuple}
    predecessor_sha256::String
    writer::Function
end

function _superrad_stage_recorder(stage_writer::Function;
                                  records::Vector{NamedTuple}=NamedTuple[],
                                  predecessor_sha256::AbstractString=repeat("0", 64))
    occursin(r"^[0-9a-f]{64}$", predecessor_sha256) ||
        throw(Step3Error(:INVALID_REFERENCE_IDENTITY,
            "stage recorder predecessor identity must be SHA-256"))
    return SuperRadSessionStageRecorder(records, String(predecessor_sha256),
                                        stage_writer)
end

function _superrad_record_session_stage!(recorder::SuperRadSessionStageRecorder,
                                         stage::Symbol, payload::NamedTuple;
                                         status::Symbol=:PASSED)
    body = (schema="cyax252-superrad-session-stage-v1",
            sequence=length(recorder.records) + 1,
            stage=String(stage), status=String(status),
            predecessor_sha256=recorder.predecessor_sha256, payload)
    body_bytes = _canonical_json_bytes(body)
    record_sha256 = bytes2hex(SHA.sha256(body_bytes))
    record = merge(body, (record_sha256=record_sha256,))
    record_bytes = _canonical_json_bytes(record)
    recorder.writer(record, record_bytes)
    push!(recorder.records, record)
    recorder.predecessor_sha256 = record_sha256
    return record
end

function _superrad_stage_failure(err)
    return (category=err isa Step3Error ? String(err.category) :
                String(nameof(typeof(err))),
            detail=err isa Step3Error ? err.message : sprint(showerror, err))
end

function _superrad_perform_session_stage!(recorder::SuperRadSessionStageRecorder,
                                          stage::Symbol, action::Function,
                                          summarize::Function=identity)
    try
        value = action()
        _superrad_record_session_stage!(recorder, stage, summarize(value))
        return (value=value, failure=nothing)
    catch err
        failure = _superrad_stage_failure(err)
        try
            _superrad_record_session_stage!(recorder, stage, failure;
                                            status=:FAILED)
        catch writer_error
            return (value=nothing,
                    failure=(stage=String(stage), category=failure.category,
                        detail=failure.detail,
                        record_write_error=String(nameof(typeof(writer_error)))))
        end
        return (value=nothing, failure=(stage=String(stage), failure...))
    end
end

const _SUPERRAD_RUNTIME_IDENTITY_REQUIRED_KEYS = (
    :runtime_manifest_sha256,
    :runtime_files,
    :superrad_version,
    :source_sha256,
    :package_manifest_sha256,
    :resource_manifest_sha256,
    :python_version,
    :numpy_version,
    :scipy_version,
    :qhull_version,
    :qhull_identity,
    :libm_identity,
    :qhull_options,
    :module_paths,
    :scipy_source_receipt,
    :launcher_identity)

const _SUPERRAD_GEOMETRY_ADAPTER_REQUIRED_KEYS =
    (:triangulations, :boundary, :identities)

function run_superrad_pycall_triangulation_validation(
        reference_session_factory::Function,
        grid::SuperRadGridData,
        manifest::NamedTuple,
        julia_evaluator::Function;
        guard_record::Union{Nothing,NamedTuple}=nothing,
        guard_factory::Union{Nothing,Function}=nothing,
        julia_preflight::Function=() -> (status="IN_MEMORY_GRID_ONLY",),
        preflight::Function,
        reference_instance_check::Function,
        runtime_identity::Function,
        prepare_geometry::Function,
        boundary_binding::Symbol,
        boundary_evidence::AbstractString,
        boundary_interpolators=nothing,
        reference_boundary_expectation::Union{Nothing,Function}=nothing,
        stage_recorder::Union{Nothing,SuperRadSessionStageRecorder}=nothing,
        stage_writer::Function=((record, bytes) -> nothing))
    recorder = isnothing(stage_recorder) ? _superrad_stage_recorder(stage_writer) :
                                           stage_recorder
    stages = recorder.records
    stage_record = (stage, payload; status=:PASSED) ->
        _superrad_record_session_stage!(recorder, stage, payload; status)
    perform_stage = (stage, action, summarize=identity) ->
        _superrad_perform_session_stage!(recorder, stage, action, summarize)
    failed_result = function (failure)
        return (status=:FAILED, failed_stage=failure.stage,
                failure, stage_records=Tuple(stages),
                session_consumed=any(record -> record.stage == "comparison_start",
                                     stages),
                final_stage_sha256=recorder.predecessor_sha256,
                synthetic_manifest_sha256=hasproperty(manifest, :sha256) ?
                    manifest.sha256 : nothing)
    end

    manifest_stage = perform_stage(:manifest, () ->
        verify_superrad_validation_manifest(manifest),
        verified -> (sha256=verified.sha256,
                     point_count=length(verified.coordinates),
                     bytes=length(verified.bytes)))
    isnothing(manifest_stage.failure) || return failed_result(manifest_stage.failure)

    environment_stage = perform_stage(:julia_preflight, () -> begin
        verify_superrad_grid_data(grid)
        source_preflight = julia_preflight()
        source_preflight isa NamedTuple ||
            throw(Step3Error(:INVALID_SUPERRAD_PREFLIGHT,
                             "Julia archive preflight must return a named tuple"))
        return (julia_version=string(VERSION),
                active_project=something(Base.active_project(), ""),
                validation_tmpdir=get(ENV, "CYAX252_STEP3_TMPDIR", ""),
                grid_sha256=grid.ordered_data_sha256,
                grid_source_sha256=grid.source_sha256,
                fits_expected_sha256=SUPERRAD_FITS_SHA256,
                source_preflight)
    end)
    isnothing(environment_stage.failure) || return failed_result(environment_stage.failure)

    guard_supplier = isnothing(guard_factory) ? (() -> guard_record) : guard_factory
    guard_stage = perform_stage(:preentry_guard,
        () -> verify_superrad_preentry_guard_record(manifest, guard_supplier()),
        value -> (sha256=value.sha256,
                  frozen_identity_sha256=value.frozen_identity_sha256,
                  public_sample_sha256=value.public_sample_sha256,
                  batch_count=length(value.batch_coordinates)))
    isnothing(guard_stage.failure) || return failed_result(guard_stage.failure)
    verified_guard_record = guard_stage.value

    boundary_stage = perform_stage(:boundary_preflight, () -> begin
        (boundary_binding in (:shared_hull, :separate_triangulations) &&
         !isempty(strip(boundary_evidence))) ||
            throw(Step3Error(:INVALID_TRIANGULATION_ROLE,
                             "boundary geometry inventory is required"))
        return (binding=String(boundary_binding),
                evidence=String(boundary_evidence))
    end)
    isnothing(boundary_stage.failure) || return failed_result(boundary_stage.failure)

    preflight_stage = perform_stage(:pycall_preflight, preflight,
        value -> value isa NamedTuple ? value : (result=String(nameof(typeof(value))),))
    isnothing(preflight_stage.failure) || return failed_result(preflight_stage.failure)

    identity_stage = perform_stage(:runtime_identity, runtime_identity,
        identity -> begin
            identity isa NamedTuple || throw(Step3Error(:INVALID_REFERENCE_IDENTITY,
                "runtime identity adapter must return a named tuple"))
            missing_keys = filter(key -> !haskey(identity, key),
                                  _SUPERRAD_RUNTIME_IDENTITY_REQUIRED_KEYS)
            isempty(missing_keys) ||
                throw(Step3Error(:INVALID_REFERENCE_IDENTITY,
                    string("runtime identity omitted required keys: ",
                           join(string.(missing_keys), ", "))))
            (manifest_sha256=identity.runtime_manifest_sha256,
             superrad_version=identity.superrad_version,
             source_sha256=identity.source_sha256,
             package_manifest_sha256=identity.package_manifest_sha256,
             resource_manifest_sha256=identity.resource_manifest_sha256,
             python_version=identity.python_version,
             numpy_version=identity.numpy_version,
             scipy_version=identity.scipy_version,
             qhull_version=identity.qhull_version,
             qhull_identity=identity.qhull_identity,
             libm_identity=identity.libm_identity,
             qhull_options=identity.qhull_options,
             module_paths=identity.module_paths,
             runtime_files=identity.runtime_files,
             scipy_source_receipt=identity.scipy_source_receipt,
             launcher_identity=identity.launcher_identity)
        end)
    isnothing(identity_stage.failure) || return failed_result(identity_stage.failure)
    reference_identity = identity_stage.value

    factory_stage = perform_stage(:reference_factory, reference_session_factory,
        session -> (instance_present=session isa NamedTuple && haskey(session, :instance),
                    evaluator_present=session isa NamedTuple && haskey(session, :evaluator),
                    evaluator_is_function=session isa NamedTuple &&
                        haskey(session, :evaluator) && session.evaluator isa Function))
    isnothing(factory_stage.failure) || return failed_result(factory_stage.failure)
    reference_session = factory_stage.value

    instance_stage = perform_stage(:reference_instance_check, () -> begin
        (reference_session isa NamedTuple &&
         haskey(reference_session, :instance) &&
         haskey(reference_session, :evaluator) &&
         reference_session.evaluator isa Function &&
         reference_instance_check(reference_session)) ||
            throw(Step3Error(:INVALID_REFERENCE_INSTANCE,
                "reference factory must return validated default/forced-fit instances and an evaluator"))
        return (verified=true,)
    end)
    isnothing(instance_stage.failure) || return failed_result(instance_stage.failure)

    geometry_stage = perform_stage(:geometry, () -> prepare_geometry(
        reference_session.instance, grid, reference_identity;
        boundary_binding, boundary_evidence, boundary_interpolators,
        record_stage=stage_record),
        value -> begin
            value isa NamedTuple ||
                throw(Step3Error(:INVALID_TRIANGULATION,
                    "geometry adapter must return a named tuple"))
            missing_keys = filter(key -> !haskey(value, key),
                                  _SUPERRAD_GEOMETRY_ADAPTER_REQUIRED_KEYS)
            isempty(missing_keys) ||
                throw(Step3Error(:INVALID_TRIANGULATION,
                    string("geometry adapter omitted required keys: ",
                           join(string.(missing_keys), ", "))))
            (boundary_binding=String(value.boundary.binding),
             geometry_roles=Tuple(String(role) for role in keys(value.identities)),
             identity_sha256=bytes2hex(SHA.sha256(_canonical_json_bytes(
                 _superrad_plain_geometry_identities(value.identities)))))
        end)
    isnothing(geometry_stage.failure) || return failed_result(geometry_stage.failure)
    verified = geometry_stage.value

    comparison_stage = perform_stage(:comparison, () -> compare_superrad_manifest(
        manifest,
        coordinate -> _superrad_validation_output(
            julia_evaluator(coordinate, grid, verified.triangulations)),
        coordinate -> _superrad_validation_output(
            reference_session.evaluator(coordinate));
        collision_guard=(coordinates -> coordinates === manifest.coordinates),
        reference_boundary_expectation,
        record_comparison_start=record -> stage_record(
            :comparison_start, _superrad_json_safe(record)),
        record_boundary_expectation=record ->
            stage_record(:comparison_reference_boundary_expectation, record),
        record_point=point -> stage_record(:comparison_point_outputs, point)),
        _superrad_comparison_stage_record)
    isnothing(comparison_stage.failure) || return failed_result(comparison_stage.failure)
    comparison_batch = comparison_stage.value

    records = NamedTuple[]
    for comparison in comparison_batch.results
        coordinate = comparison.coordinate
        push!(records, (
            coordinate=coordinate,
            input_bits=(alpha=bitstring(coordinate.alpha),
                        spin=bitstring(coordinate.spin),
                        mu_eV=bitstring(coordinate.mu_eV),
                        rg_eV_inverse=bitstring(coordinate.rg_eV_inverse)),
            julia_values=comparison.values,
            reference_values=comparison.reference_values,
            julia_output_identities=comparison.julia_output_identities,
            reference_output_identities=comparison.reference_output_identities,
            julia_finite_mask=comparison.julia_finite_mask,
            reference_finite_mask=comparison.reference_finite_mask,
            relative_errors=comparison.relative_errors,
            s1_checks=comparison.s1_checks,
            boundary_split=comparison.boundary_split,
            failures=comparison.failures,
            status=comparison.status))
    end
    return (status=:COMPLETE, comparisons=records,
            maximum_relative_errors=comparison_batch.maximum_relative_errors,
            failure_count=comparison_batch.failure_count,
            point_count=comparison_batch.point_count,
            session_consumed=any(record -> record.stage == "comparison_start",
                                 stages),
            preentry_guard=verified_guard_record,
            verified_geometry=verified,
            reference_identity,
            stage_records=Tuple(stages),
            final_stage_sha256=recorder.predecessor_sha256,
            synthetic_manifest_sha256=manifest.sha256)
end

function _superrad_plain_geometry_identities(identities::AbstractDict)
    entries = NamedTuple[]
    for (role, value) in sort!(collect(identities); by=pair -> String(pair.first))
        push!(entries, (role=String(role),
                        content_sha256=value.content_sha256,
                        point_count=value.point_count,
                        simplex_count=value.simplex_count,
                        inventory_sha256=value.inventory_sha256,
                        qhull_object_inventory_sha256=value.qhull_object_inventory_sha256,
                        coplanar_count=value.coplanar_count,
                        duplicate_point_count=value.duplicate_point_count,
                        nonincident_point_count=value.nonincident_point_count,
                        ledger_sha256=value.ledger_sha256,
                        code_sha256=value.code_sha256))
    end
    return Tuple(entries)
end
