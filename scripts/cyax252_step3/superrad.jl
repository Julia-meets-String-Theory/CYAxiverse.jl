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
const SUPERRAD_GRID_SHAPE = (320, 320)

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
    ordinate_indices::Vector{Int64} # one-based indices in C-order grid arrays
    content_sha256::String
    compressed_sha256::String
    derived_state_sha256::String
end

function _triangulation_derived_sha256(neighbors, first_incident, origins,
                                       inverse_transforms, ordinate_indices)
    io = IOBuffer()
    print(io, "cyax252-superrad-triangulation-derived-v1\n")
    for array in (neighbors, first_incident, origins, inverse_transforms,
                  ordinate_indices)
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
        dx2, dy2 = points[p2, 1] - x1, points[p2, 2] - y1
        dx3, dy3 = points[p3, 1] - x1, points[p3, 2] - y1
        determinant = dx2 * dy3 - dx3 * dy2
        isfinite(determinant) && !iszero(determinant) ||
            throw(Step3Error(:INVALID_TRIANGULATION, "simplex is collinear or numerically invalid"))
        origins[triangle, 1], origins[triangle, 2] = x1, y1
        inverse_transforms[1, 1, triangle] = dy3 / determinant
        inverse_transforms[1, 2, triangle] = -dx3 / determinant
        inverse_transforms[2, 1, triangle] = -dy2 / determinant
        inverse_transforms[2, 2, triangle] = dx2 / determinant
        all(isfinite, view(inverse_transforms, :, :, triangle)) ||
            throw(Step3Error(:INVALID_TRIANGULATION, "simplex transform is nonfinite"))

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

    state_sha256 = _triangulation_derived_sha256(neighbors, first_incident, origins,
                                                 inverse_transforms, ordinate_indices)
    return SuperRadTriangulation(role, points, simplices, neighbors, first_incident,
                                 origins, inverse_transforms, ordinate_indices,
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
    _triangulation_derived_sha256(data.neighbors, data.first_incident, data.origins,
                                 data.inverse_transforms, data.ordinate_indices) ==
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
                                     grid::SuperRadGridData)
    verify_superrad_grid_data(grid)
    verify_superrad_triangulation(data)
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
    return bound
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
    dx, da = y - data.origins[simplex, 1], spin - data.origins[simplex, 2]
    λ2 = data.inverse_transforms[1, 1, simplex] * dx +
         data.inverse_transforms[1, 2, simplex] * da
    λ3 = data.inverse_transforms[2, 1, simplex] * dx +
         data.inverse_transforms[2, 2, simplex] * da
    return (1.0 - λ2 - λ3, λ2, λ3)
end

_simplex_contains(weights::NTuple{3,Float64}) =
    all(weight -> -SUPERRAD_FIND_SIMPLEX_TOLERANCE <= weight <=
                   1.0 + SUPERRAD_FIND_SIMPLEX_TOLERANCE, weights)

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
            simplex != 0 &&
                return (simplex=simplex, weights=_simplex_weights(data, simplex, y, spin))
        end
    end
    nearest != 0 || return nothing
    simplex = data.first_incident[nearest]
    simplex != 0 || return nothing
    for _ in 1:size(data.simplices, 1)
        weights = _simplex_weights(data, simplex, y, spin)
        _simplex_contains(weights) && return (simplex=simplex, weights=weights)
        opposite = argmin(weights)
        neighbor = data.neighbors[simplex, opposite]
        neighbor == 0 && return nothing
        simplex = neighbor
    end
    # Numerical degeneracy in a walk is rare; an ordered scan is the exact
    # fallback and retains the source simplex order for edge ties.
    for candidate in axes(data.simplices, 1)
        weights = _simplex_weights(data, candidate, y, spin)
        _simplex_contains(weights) && return (simplex=candidate, weights=weights)
    end
    return nothing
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

function _compare_value(key::Symbol, x, y, relative_tolerance::Float64, errors)
    if x isa Bool || y isa Bool
        (x isa Bool && y isa Bool && x == y) ||
            throw(Step3Error(:COMPARISON_LABEL_MISMATCH,
                             "Julia and reference boolean labels differ for $(key)"))
        return nothing
    end
    if x isa Real && y isa Real
        left, right = Float64(x), Float64(y)
        (isnan(left) == isnan(right) && isfinite(left) == isfinite(right)) ||
            throw(Step3Error(:FINITE_MASK_MISMATCH,
                             "Julia and reference finite masks differ for $(key)"))
        (isfinite(left) || isnan(left)) ||
            throw(Step3Error(:UNEXPECTED_INFINITY,
                             "comparison output $(key) is infinite"))
        if isfinite(left)
            signbit(left) == signbit(right) ||
                throw(Step3Error(:SIGN_MISMATCH,
                                 "Julia and reference signs differ for $(key)"))
            if !iszero(left) && !iszero(right)
                error = abs(left - right) / max(abs(left), abs(right))
                error <= relative_tolerance ||
                    throw(Step3Error(:VALUE_MISMATCH,
                                     "relative error exceeds the frozen comparison bound for $(key)"))
                errors[key] = error
            elseif left != right
                throw(Step3Error(:ZERO_MISMATCH,
                                 "exact-zero agreement failed for $(key)"))
            end
        end
        return nothing
    end
    isequal(x, y) ||
        throw(Step3Error(:COMPARISON_LABEL_MISMATCH,
                         "Julia and reference labels differ for $(key)"))
    return nothing
end

"""Compare two predeclared callback outputs without invoking either source."""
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
    for coordinate in coordinates
        j = julia_evaluator(coordinate)
        r = reference_evaluator(coordinate)
        (j isa NamedTuple && r isa NamedTuple) ||
            throw(Step3Error(:INVALID_COMPARISON_RESULT,
                             "comparison callbacks must return named tuples"))
        keys(j) == keys(r) ||
            throw(Step3Error(:COMPARISON_FIELD_MISMATCH,
                             "comparison fields differ"))
        errors = Dict{Symbol,Float64}()
        for key in keys(j)
            _compare_value(key, j[key], r[key], relative_tolerance, errors)
        end
        push!(results, (coordinate=coordinate, values=j,
                        reference_values=r, relative_errors=errors))
    end
    return results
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
    return compare_superrad_batch(manifest.coordinates, julia_evaluator,
                                  reference_evaluator; collision_guard,
                                  relative_tolerance)
end
