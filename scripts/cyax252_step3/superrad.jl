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
const SUPERRAD_PACKAGE_MANIFEST_SHA256 = "005f084eb07858fc45f27066c0d0ee4b3e42744fc4d50fdc38b8d6bcdcb7de52"
const SUPERRAD_RESOURCE_MANIFEST_SHA256 = "7d79302367a0bd0d40def46414da1b3872533746a327feb6620cfaee17d35981"
const SUPERRAD_M2_RESOURCE_SHA256 = "bae7b0085588b1e3301c3d4a9bbd10963ffb986b56a7d94ee0454d264d8191c6"
const SUPERRAD_FREQSHIFT_RESOURCE_SHA256 = "d9bf8934546c4cf33f18574e6554f1e4e0bc08085f12de5b1ce93e3553dd9c26"
const SUPERRAD_SATURATION_RESOURCE_SHA256 = "93e86d4cca36dc451f4947c3a13f9ade7439858578220589c79586dec072d2e2"
const SUPERRAD_SCIPY_VERSION = "1.18.0"
const SUPERRAD_PUBLIC_SAMPLE_SHA256 = "d2e2f88abcdbd6a545f4c20d071df844b253fefbadcd20bd601734bacbdf1318"
const SUPERRAD_PUBLIC_SAMPLE_ROW_COUNT = 1838
const SUPERRAD_FROZEN_REFERENCE_COUNT = 177
const SUPERRAD_NAMED_EXCLUSION_COUNT = 7
const SUPERRAD_RUNTIME_FILE_SHA256 = (
    "rel_sca_cloud.py" => SUPERRAD_SOURCE_SHA256,
    "data/m1_sc_mds.npz" => SUPERRAD_GRID_SHA256,
    "data/sc_fits.npz" => SUPERRAD_FITS_SHA256,
    "data/m2_sc_mds.npz" => SUPERRAD_M2_RESOURCE_SHA256,
    "data/scalar_freqshift_m1_interp.npz" => SUPERRAD_FREQSHIFT_RESOURCE_SHA256,
    "data/sc_sat_gw.npz" => SUPERRAD_SATURATION_RESOURCE_SHA256)
const SUPERRAD_GRID_SHAPE = (320, 320)
const SUPERRAD_ILL_CONDITIONED_RCOND = 1000 * eps(Float64)
const SUPERRAD_BROAD_SIMPLEX_TOLERANCE = 100 * eps(Float64)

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
    simplex_vertices::Matrix{UInt64} # zero-based source simplex order
    coplanar_rows::Matrix{Int64} # raw SciPy point/facet/nearest-vertex indices
    metadata::NamedTuple
end

function SuperRadReferenceInventory(role::Symbol, nan_transform_simplices,
                                    nonincident_points, simplex_vertices,
                                    coplanar_rows, metadata::NamedTuple)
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
    return SuperRadReferenceInventory(role, nan_rows, nonincident, vertices,
                                      rows, metadata)
end

function verify_superrad_reference_inventory(data::SuperRadTriangulation,
                                             inventory::SuperRadReferenceInventory)
    inventory.role === data.role ||
        throw(Step3Error(:INVALID_REFERENCE_INVENTORY,
                         "reference inventory role differs from the triangulation"))
    inventory.simplex_vertices == data.simplices ||
        throw(Step3Error(:SUPERRAD_INVENTORY_MISMATCH,
                         "reference and Julia simplex vertex incidence differs"))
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
                            ("vertices", inventory.simplex_vertices),
                            ("coplanar", inventory.coplanar_rows))
        print(io, label, ':', size(values), '\n')
        write(io, reinterpret(UInt8, vec(values)))
    end
    return bytes2hex(SHA.sha256(take!(io)))
end

function superrad_triangulation_inventory(data::SuperRadTriangulation)
    return (role=data.role,
            nan_transform_simplices=copy(data.invalid_transform_simplices),
            zero_area_simplices=copy(data.zero_area_simplices),
            ill_conditioned_simplices=copy(data.ill_conditioned_simplices),
            invalid_transform_simplices=copy(data.invalid_transform_simplices),
            nonincident_points=copy(data.nonincident_points),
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
    point_keys = [(iszero(points[i, 1]) ? 0.0 : points[i, 1],
                   iszero(points[i, 2]) ? 0.0 : points[i, 2]) for i in 1:npoints]
    length(unique(point_keys)) == npoints ||
        throw(Step3Error(:INVALID_TRIANGULATION, "triangulation contains duplicate point bit patterns"))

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
                matrix_norm = max(abs(dx1) + abs(dx2), abs(dy1) + abs(dy2))
                inverse_norm = max(abs(inverse[1]) + abs(inverse[2]),
                                   abs(inverse[3]) + abs(inverse[4]))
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

"""Hash-before-decode reader for a fixed schema-v1 Qhull geometry asset.

The uncompressed payload is the `CYAX252-SR-TRI` binary format documented by
`encode_superrad_triangulation`: an ordered point table followed by ordered
zero-based simplex rows. The compressed and content SHA-256 values bind each
role-specific file. `decompress_zstd` is only the compression adapter; the
port validates and consumes the bound points and simplices directly.
"""
function load_superrad_triangulation(path::AbstractString;
                                     decompress_zstd::Function,
                                     expected_role::Symbol,
                                     expected_content_sha256::AbstractString,
                                     expected_compressed_sha256::AbstractString)
    for digest in (expected_content_sha256, expected_compressed_sha256)
        occursin(r"^[0-9a-f]{64}$", digest) ||
            throw(Step3Error(:INVALID_IDENTITY, "triangulation identity is not SHA-256"))
    end
    isfile(path) || throw(Step3Error(:SUPERRAD_RESOURCE_UNAVAILABLE,
                                     "bound SuperRad triangulation file is unavailable"))
    compressed = read(path)
    compressed_digest = bytes2hex(SHA.sha256(compressed))
    compressed_digest == expected_compressed_sha256 ||
        throw(Step3Error(:SUPERRAD_IDENTITY_MISMATCH,
                         "compressed triangulation digest differs"))
    content = decompress_zstd(compressed)
    content isa AbstractVector{UInt8} ||
        throw(Step3Error(:INVALID_TRIANGULATION, "zstd adapter must return bytes"))
    bytes2hex(SHA.sha256(content)) == expected_content_sha256 ||
        throw(Step3Error(:SUPERRAD_IDENTITY_MISMATCH,
                         "uncompressed triangulation digest differs"))
    return parse_superrad_triangulation(content; expected_role,
                                        compressed_sha256=compressed_digest)
end

function bind_superrad_triangulation(data::SuperRadTriangulation,
                                     grid::SuperRadGridData;
                                     reference_inventory::Union{Nothing,SuperRadReferenceInventory}=nothing)
    verify_superrad_grid_data(grid)
    verify_superrad_triangulation(data)
    inventory_sha256 = isnothing(reference_inventory) ? nothing :
        verify_superrad_reference_inventory(data, reference_inventory)
    point_lookup = Dict{Tuple{UInt64,UInt64},Int64}()
    for index in eachindex(grid.y)
        isfinite(grid.y[index]) && isfinite(grid.spin[index]) ||
            throw(Step3Error(:INVALID_SUPERRAD_GRID, "grid coordinates must be finite"))
        key = (reinterpret(UInt64, grid.y[index]), reinterpret(UInt64, grid.spin[index]))
        haskey(point_lookup, key) &&
            throw(Step3Error(:INVALID_SUPERRAD_GRID, "grid has duplicate coordinate bit patterns"))
        point_lookup[key] = index
    end
    ordinate_indices = Vector{Int64}(undef, size(data.points, 1))
    for point in axes(data.points, 1)
        key = (reinterpret(UInt64, data.points[point, 1]),
               reinterpret(UInt64, data.points[point, 2]))
        index = get(point_lookup, key, Int64(0))
        index != 0 ||
            throw(Step3Error(:SUPERRAD_IDENTITY_MISMATCH,
                             "triangulation points do not map bitwise to the bound C-order resource"))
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
    all(weight -> -eps(Float64) <= weight <= 1.0 + eps(Float64), weights)

function _broad_shared_face_contains(weights::NTuple{3,Float64},
                                     shared_face_opposite::Int)
    all(index -> -SUPERRAD_BROAD_SIMPLEX_TOLERANCE <= weights[index] <=
                 1.0 + eps(Float64), 1:3) &&
    all(index -> index == shared_face_opposite || weights[index] >= -eps(Float64),
        1:3)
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
            for _ in 1:size(data.simplices, 1)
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

function interpolate_superrad_grid(data::SuperRadGridData,
                                    triangulations::SuperRadTriangulationSet,
                                    y::Real, spin::Real)
    verify_superrad_grid_data(data)
    yy = Float64(y)
    if yy == 1.0 && triangulations.boundary_binding === :separate_triangulations
        wr_geometry, wi_geometry = triangulations.wr_boundary, triangulations.wi_boundary
    else
        wr_geometry, wi_geometry = triangulations.wr, triangulations.wi
    end
    verify_superrad_ordinate_binding(wr_geometry, data; verify_integrity=false)
    verify_superrad_ordinate_binding(wi_geometry, data; verify_integrity=false)
    wr = interpolate_superrad_triangulation(wr_geometry, data.wr, y, spin)
    wi = interpolate_superrad_triangulation(wi_geometry, data.wi, y, spin)
    return (wr=wr, wi=wi)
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
        "cmat1" => (shape=(4, 3), descriptor="<f8"))
    grid_members = Dict(key => (shape=SUPERRAD_GRID_SHAPE, descriptor="<f8")
                        for key in ("y", "a", "alpha", "wr", "wi"))
    fits = preflight_superrad_npz(fits_path; expected_sha256=fits_sha256,
                                  expected_members=fits_members)
    grid = preflight_superrad_npz(grid_path; expected_sha256=grid_sha256,
                                  expected_members=grid_members)
    return (fits=fits, grid=grid)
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
    h = sqrt(1.0 - a64^2)
    omega_h = a64 / (2.0 * (1.0 + h))
    t = 9.0 * m64 * (m64 + 1.0)^2 * omega_h * beta64^2 +
        sqrt(complex(81.0 * m64^2 * (1.0 + m64)^4 * omega_h^2 * beta64^4 -
                     24.0 * (1.0 + m64)^6 * beta64^6, 0.0))
    (isfinite(real(t)) && isfinite(imag(t)) && !iszero(t)) ||
        throw(Step3Error(:INVALID_MAP, "SuperRad map root is zero or nonfinite"))
    cube_root_3 = 3.0^(1.0 / 3.0)
    complex_power = (cube_root_3 + im * 3.0^(5.0 / 6.0)) * t^(2.0 / 3.0)
    negative_branch = 4.0 * complex(-3.0, 0.0)^(2.0 / 3.0) *
                      (m64 + 1.0)^2 * beta64^2
    denominator = 6.0 * t^(1.0 / 3.0) * beta64
    (isfinite(real(denominator)) && isfinite(imag(denominator)) && !iszero(denominator)) ||
        throw(Step3Error(:INVALID_MAP, "SuperRad map denominator is zero or nonfinite"))
    L = real((complex_power - negative_branch) / denominator)
    (isfinite(L) && !iszero(L - alpha064)) ||
        throw(Step3Error(:INVALID_MAP, "SuperRad maximum-alpha map is invalid"))
    y = (alpha64 - alpha064) / (L - alpha064)
    isfinite(y) || throw(Step3Error(:INVALID_MAP, "SuperRad y is nonfinite"))
    return (L=L, y=y, omega_h=omega_h, h=h, alpha0=alpha064)
end

"""SuperRad explicit real-frequency fit, in dimensionless r_g*omega_R."""
function fit_real(alpha::Real, spin::Real, fits::SuperRadFits)
    α, a = Float64(alpha), Float64(spin)
    all(isfinite, (α, a)) || return NaN
    (α > 0 && 0 <= a < 1 && α < 0.18) || return NaN
    b = sqrt(1.0 - a^2)
    r_fit = α * (1.0 - α^2 / 8.0 - 17.0 * α^4 / 128.0 + a * α^5 / 12.0)
    r_fit += α * 0.0028391854462700 * α^5 * (a * b - a)
    for p in 6:8
        for q in 0:3
            r_fit += α^(p + 1) * (1.0 - a^2)^(q / 2.0) * fits.amat1[p - 5, q + 1]
        end
    end
    return r_fit
end

"""SuperRad explicit imaginary-frequency fit, in dimensionless r_g*W."""
function fit_imaginary(alpha::Real, spin::Real, fits::SuperRadFits;
                       real_fit::Union{Nothing,Real}=nothing)
    α, a = Float64(alpha), Float64(spin)
    all(isfinite, (α, a)) || return NaN
    (α > 0 && 0 <= a < 1 && α < 0.18) || return NaN
    r_fit = isnothing(real_fit) ? fit_real(α, a, fits) : Float64(real_fit)
    isfinite(r_fit) || return NaN
    b = sqrt(1.0 - a^2)
    omega_h = a / (2.0 * (1.0 + b))
    g = 1.0 - a^2 + (a - 2.0 * r_fit * (1.0 + b))^2
    B = 1.0
    for p in 1:3
        for q in 0:3
            B += α^p * (a^(q + 1) * fits.bmat1[q + 1, p] +
                        fits.cmat1[q + 1, p] * (1.0 - a^2)^(q / 2.0))
        end
    end
    return B * (-2.0 * (1.0 + b) * g * α^9 * (r_fit - omega_h) / 48.0)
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
                             true, true, true, :expected_y_gt_one_nan)
    end
    if !isfinite(wr) || !isfinite(wi)
        return SuperRadPoint(:UNRESOLVED, nothing, nothing, map.y, true, true,
                             false, map.y == 1 ? :boundary_nan : :unexpected_grid_nan)
    end
    r_dimensionless = α * wr
    # The source's imaginary path invokes its normal real-frequency path at
    # zero cloud mass; keep the signed r-O factor exactly as specified.
    w_dimensionless = -exp(wi) * (r_dimensionless - map.omega_h)
    isfinite(r_dimensionless) && isfinite(w_dimensionless) ||
        return SuperRadPoint(:UNRESOLVED, nothing, nothing, map.y, true, true,
                             false, :nonfinite_frequency)
    return SuperRadPoint(:FINITE, r_dimensionless / rg,
                         w_dimensionless / rg, map.y, true, true,
                         false, :ok)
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
    (:y, :L, :O, :omega_r_eV, :w_eV, :fit_real_eV, :fit_imaginary_eV,
     :fit_valid, :branch, :status, :saturation_strip,
     :non_superradiant, :domain_status)

function _superrad_validation_output(result)
    result isa NamedTuple && keys(result) == SUPERRAD_VALIDATION_OUTPUT_FIELDS ||
        throw(Step3Error(:COMPARISON_FIELD_MISMATCH,
                         "validation evaluators must report every frozen SuperRad field in order"))
    return result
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

_superrad_field_identities(values::NamedTuple) =
    NamedTuple{keys(values)}(Tuple(value isa AbstractFloat ? bitstring(value) : value
                                   for value in values))

_superrad_field_mask(values::NamedTuple) =
    NamedTuple{keys(values)}(Tuple(value isa Bool ? nothing :
                                   value isa Real ? isfinite(value) : nothing
                                   for value in values))

"""Compare every declared point, retaining per-field mismatches and unavailable calls."""
function compare_superrad_batch(coordinates::AbstractVector,
                               julia_evaluator::Function,
                               reference_evaluator::Function;
                               collision_guard::Function,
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
    for coordinate in coordinates
        julia_call = _superrad_call_record(julia_evaluator, coordinate, :julia)
        reference_call = _superrad_call_record(reference_evaluator, coordinate, :reference)
        errors = Dict{Symbol,Float64}()
        failures = NamedTuple[]
        if !isnothing(julia_call.failure)
            push!(failures, merge((side=:julia,), julia_call.failure))
        end
        if !isnothing(reference_call.failure)
            push!(failures, merge((side=:reference,), reference_call.failure))
        end
        j, r = julia_call.value, reference_call.value
        if !isnothing(j) && !isnothing(r)
            if keys(j) != keys(r)
                push!(failures, (side=:comparison,
                                 category=:COMPARISON_FIELD_MISMATCH,
                                 detail="callback field keys or order differ"))
            else
                for key in keys(j)
                    field_error = _compare_value(key, j[key], r[key],
                                                 relative_tolerance, errors)
                    isnothing(field_error) || push!(failures,
                        (side=:comparison, category=field_error.category,
                         field=field_error.field,
                         detail=string("field ", field_error.field,
                                       " failed ", field_error.category)))
                end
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
                                   relative_tolerance::Float64=SUPERRAD_RELATIVE_TOLERANCE)
    expected = _superrad_manifest_bytes(manifest.coordinates, Float64(sqrt(1.0 / 2.0)))
    expected == manifest.bytes && bytes2hex(SHA.sha256(expected)) == manifest.sha256 ||
        throw(Step3Error(:MANIFEST_IDENTITY_MISMATCH,
                         "comparison manifest differs from its frozen bytes"))
    comparison = compare_superrad_batch(manifest.coordinates, julia_evaluator,
                                        reference_evaluator; collision_guard,
                                        relative_tolerance)
    return merge(comparison, (manifest_sha256=manifest.sha256,))
end

"""Run the frozen session workflow through injected runtime adapters.

This orchestration layer has no PyCall dependency. The optional PyCall harness
provides the preflight, instance check, live identity, and geometry preparation
callbacks; tests can exercise the complete ordering and comparison behavior
with synthetic stubs.
"""
function run_superrad_pycall_triangulation_validation(
        reference_session_factory::Function,
        grid::SuperRadGridData,
        manifest::NamedTuple,
        julia_evaluator::Function;
        guard_record::NamedTuple,
        preflight::Function,
        reference_instance_check::Function,
        runtime_identity::Function,
        prepare_geometry::Function,
        boundary_binding::Symbol,
        boundary_evidence::AbstractString,
        boundary_interpolators=nothing)
    verify_superrad_preentry_guard_record(manifest, guard_record)
    boundary_binding in (:shared_hull, :separate_triangulations) ||
        throw(Step3Error(:INVALID_TRIANGULATION_ROLE,
                         "boundary geometry inventory is required"))
    isempty(strip(boundary_evidence)) &&
        throw(Step3Error(:INVALID_TRIANGULATION_ROLE,
                         "boundary inventory evidence must be recorded"))
    preflight()
    reference_session = reference_session_factory()
    (reference_session isa NamedTuple &&
     haskey(reference_session, :instance) &&
     haskey(reference_session, :evaluator) &&
     reference_session.evaluator isa Function &&
     reference_instance_check(reference_session.instance)) ||
        throw(Step3Error(:INVALID_REFERENCE_INSTANCE,
                         "reference session factory must return a verified instance and evaluator closure"))
    reference_identity = runtime_identity()
    reference_identity isa NamedTuple ||
        throw(Step3Error(:INVALID_REFERENCE_IDENTITY,
                         "runtime identity adapter must return a named tuple"))
    verified = prepare_geometry(
        reference_session.instance, grid, reference_identity;
        boundary_binding, boundary_evidence, boundary_interpolators)
    (verified isa NamedTuple && haskey(verified, :triangulations)) ||
        throw(Step3Error(:INVALID_TRIANGULATION,
                         "geometry adapter must return verified triangulations"))

    comparison_batch = compare_superrad_manifest(
        manifest,
        coordinate -> _superrad_validation_output(
            julia_evaluator(coordinate, grid, verified.triangulations)),
        coordinate -> _superrad_validation_output(
            reference_session.evaluator(coordinate));
        collision_guard=(coordinates -> coordinates === manifest.coordinates))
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
            failures=comparison.failures,
            status=comparison.status))
    end
    return (comparisons=records,
            maximum_relative_errors=comparison_batch.maximum_relative_errors,
            failure_count=comparison_batch.failure_count,
            point_count=comparison_batch.point_count,
            preentry_guard=guard_record,
            verified_geometry=verified,
            reference_identity,
            synthetic_manifest_sha256=manifest.sha256)
end
