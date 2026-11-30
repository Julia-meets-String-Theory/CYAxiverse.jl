"""Metadata for one validated NumPy array member in a bound SuperRad archive."""
struct SuperRadNPYMetadata
    shape::Tuple{Vararg{Int}}
    descriptor::String
    fortran_order::Bool
    payload_sha256::String
end

"""Decoded numeric arrays from a SHA-bound SuperRad NPZ archive."""
struct SuperRadNPZArchive
    source_sha256::String
    arrays::Dict{String,Any}
    metadata::Dict{String,SuperRadNPYMetadata}
end

const SUPERRAD_M2_GRID_SHA256 = "bae7b0085588b1e3301c3d4a9bbd10963ffb986b56a7d94ee0454d264d8191c6"
const SUPERRAD_SCALAR_SHIFT_SHA256 = "d9bf8934546c4cf33f18574e6554f1e4e0bc08085f12de5b1ce93e3553dd9c26"
const SUPERRAD_SATURATION_SHA256 = "93e86d4cca36dc451f4947c3a13f9ade7439858578220589c79586dec072d2e2"
const SUPERRAD_NPY_MEMBER_LIMIT = 64 * 1024 * 1024

_npz_fail(message::AbstractString) =
    throw(Step3Error(:INVALID_SUPERRAD_NPZ, String(message)))

function _npz_le_u16(bytes::AbstractVector{UInt8}, position::Int)
    1 <= position && position + 1 <= length(bytes) || _npz_fail("truncated ZIP integer")
    return UInt16(bytes[position]) | (UInt16(bytes[position + 1]) << 8)
end

function _npz_le_u32(bytes::AbstractVector{UInt8}, position::Int)
    1 <= position && position + 3 <= length(bytes) || _npz_fail("truncated ZIP integer")
    value = zero(UInt32)
    for byte_index in 0:3
        value |= UInt32(bytes[position + byte_index]) << (8 * byte_index)
    end
    return value
end

function _npz_le_u64(bytes::AbstractVector{UInt8}, position::Int)
    1 <= position && position + 7 <= length(bytes) || _npz_fail("truncated NPY float")
    value = zero(UInt64)
    for byte_index in 0:7
        value |= UInt64(bytes[position + byte_index]) << (8 * byte_index)
    end
    return value
end

function _npz_crc32(bytes::AbstractVector{UInt8})
    crc = typemax(UInt32)
    for byte in bytes
        crc ⊻= UInt32(byte)
        for _ in 1:8
            crc = (crc & UInt32(1)) == UInt32(1) ?
                (crc >> 1) ⊻ UInt32(0xedb88320) : crc >> 1
        end
    end
    return ~crc
end

mutable struct _SuperRadZStream
    next_in::Ptr{UInt8}
    avail_in::Cuint
    total_in::Culong
    next_out::Ptr{UInt8}
    avail_out::Cuint
    total_out::Culong
    msg::Cstring
    state::Ptr{Cvoid}
    zalloc::Ptr{Cvoid}
    zfree::Ptr{Cvoid}
    opaque::Ptr{Cvoid}
    data_type::Cint
    adler::Culong
    reserved::Culong
end

function _inflate_superrad_deflate(source::Vector{UInt8}, output_size::Int)
    0 < output_size <= SUPERRAD_NPY_MEMBER_LIMIT ||
        _npz_fail("ZIP member output exceeds the bounded reader limit")
    length(source) <= typemax(Cuint) || _npz_fail("ZIP member input exceeds zlib limits")
    output = Vector{UInt8}(undef, output_size)
    stream = Ref(_SuperRadZStream(pointer(source), Cuint(length(source)), Culong(0),
                                  pointer(output), Cuint(output_size), Culong(0),
                                  C_NULL, C_NULL, C_NULL, C_NULL, C_NULL, Cint(0),
                                  Culong(0), Culong(0)))
    version = ccall((:zlibVersion, Zlib_jll.libz), Cstring, ())
    initialized = GC.@preserve source output stream begin
        ccall((:inflateInit2_, Zlib_jll.libz), Cint,
              (Ref{_SuperRadZStream}, Cint, Cstring, Cint), stream,
              Cint(-15), version, Cint(sizeof(_SuperRadZStream)))
    end
    initialized == 0 || _npz_fail("zlib could not initialize raw DEFLATE")
    result = try
        GC.@preserve source output stream begin
            ccall((:inflate, Zlib_jll.libz), Cint,
                  (Ref{_SuperRadZStream}, Cint), stream, Cint(4))
        end
    finally
        GC.@preserve stream begin
            ccall((:inflateEnd, Zlib_jll.libz), Cint,
                  (Ref{_SuperRadZStream},), stream)
        end
    end
    result == 1 || _npz_fail("zlib rejected a raw DEFLATE member")
    stream[].total_in == length(source) || _npz_fail("zlib did not consume the complete ZIP member")
    stream[].total_out == output_size || _npz_fail("zlib output length differs from the ZIP directory")
    return output
end

function _npz_zip_members(bytes::Vector{UInt8})
    length(bytes) >= 22 || _npz_fail("ZIP archive is too short")
    lower = max(1, length(bytes) - 65_556)
    eocd = 0
    for position in (length(bytes) - 21):-1:lower
        if _npz_le_u32(bytes, position) == 0x06054b50
            comment_length = Int(_npz_le_u16(bytes, position + 20))
            position + 21 + comment_length == length(bytes) || continue
            eocd = position
            break
        end
    end
    eocd != 0 || _npz_fail("ZIP end-of-central-directory record is missing")
    _npz_le_u16(bytes, eocd + 4) == 0 && _npz_le_u16(bytes, eocd + 6) == 0 ||
        _npz_fail("multi-disk ZIP archives are unsupported")
    entries_disk = Int(_npz_le_u16(bytes, eocd + 8))
    entries = Int(_npz_le_u16(bytes, eocd + 10))
    central_size = Int(_npz_le_u32(bytes, eocd + 12))
    central_offset0 = Int(_npz_le_u32(bytes, eocd + 16))
    (entries_disk == entries && entries != typemax(UInt16) &&
     central_size != typemax(UInt32) && central_offset0 != typemax(UInt32)) ||
        _npz_fail("ZIP64 or split archives are unsupported")
    central_start = central_offset0 + 1
    central_start + central_size == eocd ||
        _npz_fail("ZIP central-directory bounds differ from the end record")

    position = central_start
    members = Dict{String,Vector{UInt8}}()
    for _ in 1:entries
        _npz_le_u32(bytes, position) == 0x02014b50 ||
            _npz_fail("invalid ZIP central-directory entry")
        flags = _npz_le_u16(bytes, position + 8)
        (flags & 0x0001) == 0 || _npz_fail("encrypted ZIP members are unsupported")
        method = _npz_le_u16(bytes, position + 10)
        expected_crc = _npz_le_u32(bytes, position + 16)
        compressed_size = Int(_npz_le_u32(bytes, position + 20))
        uncompressed_size = Int(_npz_le_u32(bytes, position + 24))
        filename_length = Int(_npz_le_u16(bytes, position + 28))
        extra_length = Int(_npz_le_u16(bytes, position + 30))
        comment_length = Int(_npz_le_u16(bytes, position + 32))
        local_offset0 = Int(_npz_le_u32(bytes, position + 42))
        next_position = position + 46 + filename_length + extra_length + comment_length
        next_position <= central_start + central_size ||
            _npz_fail("ZIP central-directory entry is truncated")
        filename_start = position + 46
        filename = String(copy(@view bytes[filename_start:filename_start + filename_length - 1]))
        isvalid(filename) || _npz_fail("ZIP member name is not valid UTF-8")

        if endswith(filename, ".npy")
            (occursin('/', filename) || occursin('\\', filename) || isempty(filename)) &&
                _npz_fail("NPY member name is not a flat array key")
            haskey(members, filename) && _npz_fail("ZIP archive repeats an NPY member")
            0 < uncompressed_size <= SUPERRAD_NPY_MEMBER_LIMIT ||
                _npz_fail("NPY member output exceeds the bounded reader limit")
            0 < compressed_size <= SUPERRAD_NPY_MEMBER_LIMIT ||
                _npz_fail("NPY member input exceeds the bounded reader limit")
            local_offset = local_offset0 + 1
            _npz_le_u32(bytes, local_offset) == 0x04034b50 ||
                _npz_fail("invalid ZIP local-file header")
            local_flags = _npz_le_u16(bytes, local_offset + 6)
            local_method = _npz_le_u16(bytes, local_offset + 8)
            local_name_length = Int(_npz_le_u16(bytes, local_offset + 26))
            local_extra_length = Int(_npz_le_u16(bytes, local_offset + 28))
            local_flags == flags && local_method == method ||
                _npz_fail("ZIP local and central headers disagree")
            local_name_start = local_offset + 30
            local_name_start + local_name_length - 1 <= length(bytes) ||
                _npz_fail("ZIP local filename is truncated")
            local_name = String(copy(@view bytes[local_name_start:local_name_start + local_name_length - 1]))
            local_name == filename || _npz_fail("ZIP local and central member names disagree")
            data_start = local_name_start + local_name_length + local_extra_length
            data_end = data_start + compressed_size - 1
            compressed_size >= 0 && data_start >= 1 && data_end < central_start ||
                _npz_fail("ZIP member payload is outside the archive")
            compressed = copy(@view bytes[data_start:data_end])
            data = if method == 0
                length(compressed) == uncompressed_size ||
                    _npz_fail("stored ZIP member length differs")
                compressed
            elseif method == 8
                _inflate_superrad_deflate(compressed, uncompressed_size)
            else
                _npz_fail("unsupported ZIP compression method")
            end
            _npz_crc32(data) == expected_crc || _npz_fail("ZIP member CRC-32 differs")
            members[filename] = data
        end
        position = next_position
    end
    position == central_start + central_size ||
        _npz_fail("ZIP central-directory size differs from its entries")
    isempty(members) && _npz_fail("ZIP archive contains no NPY arrays")
    return members
end

function _npy_metadata(bytes::Vector{UInt8}; include_payload_sha256::Bool=true)
    length(bytes) >= 10 && bytes[1:6] == UInt8[0x93, 0x4e, 0x55, 0x4d, 0x50, 0x59] ||
        _npz_fail("NPY magic or header is invalid")
    major, minor = bytes[7], bytes[8]
    header_length, header_start = if major == 1
        Int(_npz_le_u16(bytes, 9)), 11
    elseif major == 2 || major == 3
        Int(_npz_le_u32(bytes, 9)), 13
    else
        _npz_fail("NPY version is unsupported")
    end
    data_start = header_start + header_length
    data_start <= length(bytes) + 1 || _npz_fail("NPY header extends past its member")
    header = String(copy(@view bytes[header_start:data_start - 1]))
    descriptor_match = match(r"[\"']descr[\"']\s*:\s*[\"']([^\"']+)[\"']", header)
    shape_match = match(r"[\"']shape[\"']\s*:\s*\(([^)]*)\)", header)
    order_match = match(r"[\"']fortran_order[\"']\s*:\s*(True|False)", header)
    isnothing(descriptor_match) && _npz_fail("NPY dtype field is missing")
    isnothing(shape_match) && _npz_fail("NPY shape field is missing")
    isnothing(order_match) && _npz_fail("NPY order field is missing")
    descriptor = descriptor_match.captures[1]
    dtype_match = match(r"^([<>=|])([a-zA-Z])(\d+)$", descriptor)
    isnothing(dtype_match) && _npz_fail("NPY dtype descriptor is unsupported")
    byte_order, kind, itemsize = dtype_match.captures[1], dtype_match.captures[2],
                                 parse(Int, dtype_match.captures[3])
    kind == "f" && itemsize == 8 ||
        _npz_fail("SuperRad NPZ arrays must use Float64 values")
    byte_order == "|" && _npz_fail("byte-order-independent Float64 is invalid")
    tokens = filter(!isempty, strip.(split(shape_match.captures[1], ',')))
    1 <= length(tokens) <= 2 || _npz_fail("NPY array rank is unsupported")
    shape_values = parse.(Int, tokens)
    all(>(0), shape_values) || _npz_fail("NPY dimensions must be positive")
    count = 1
    for dimension in shape_values
        count <= SUPERRAD_NPY_MEMBER_LIMIT ÷ 8 ÷ dimension ||
            _npz_fail("NPY dimensions exceed the bounded reader limit")
        count *= dimension
    end
    payload_bytes = count * 8
    length(bytes) - data_start + 1 == payload_bytes ||
        _npz_fail("NPY payload byte count differs from its shape and dtype")
    little_endian = byte_order == "<" ||
                    (byte_order == "=" && Base.ENDIAN_BOM == 0x04030201)
    return (version="$(major).$(minor)", descriptor, shape=Tuple(shape_values),
            fortran_order=order_match.captures[1] == "True",
            little_endian, data_start, payload_bytes,
            payload_sha256=include_payload_sha256 ?
                bytes2hex(SHA.sha256(@view bytes[data_start:end])) : nothing)
end

function _decode_npy_float64(bytes::Vector{UInt8})
    info = _npy_metadata(bytes)
    count = info.payload_bytes ÷ 8
    values = Vector{Float64}(undef, count)
    for i in 1:count
        offset = info.data_start + 8 * (i - 1)
        bits = if info.little_endian
            _npz_le_u64(bytes, offset)
        else
            value = zero(UInt64)
            for byte_index in 0:7
                value = (value << 8) | UInt64(bytes[offset + byte_index])
            end
            value
        end
        values[i] = reinterpret(Float64, bits)
    end
    array = if length(info.shape) == 1 || info.fortran_order
        reshape(values, info.shape)
    else
        dimensions = reverse(collect(info.shape))
        permutation = Tuple(reverse(collect(1:length(info.shape))))
        permutedims(reshape(values, Tuple(dimensions)), permutation)
    end
    return array, SuperRadNPYMetadata(info.shape, info.descriptor,
                                     info.fortran_order, info.payload_sha256)
end

"""Read a bound SuperRad NPZ after checking its complete archive SHA-256."""
function read_superrad_npz(path::AbstractString;
                           expected_sha256::AbstractString)
    occursin(r"^[0-9a-f]{64}$", expected_sha256) ||
        throw(Step3Error(:INVALID_IDENTITY, "SuperRad NPZ identity is not SHA-256"))
    isfile(path) || throw(Step3Error(:SUPERRAD_RESOURCE_UNAVAILABLE,
                                     "SuperRad NPZ archive is unavailable"))
    bytes = read(path)
    digest = bytes2hex(SHA.sha256(bytes))
    digest == expected_sha256 ||
        throw(Step3Error(:SUPERRAD_IDENTITY_MISMATCH,
                         "SuperRad NPZ archive digest differs"))
    members = _npz_zip_members(bytes)
    arrays = Dict{String,Any}()
    metadata = Dict{String,SuperRadNPYMetadata}()
    for (filename, payload) in members
        key = filename[1:end-4]
        array, info = _decode_npy_float64(payload)
        arrays[key] = array
        metadata[key] = info
    end
    return SuperRadNPZArchive(digest, arrays, metadata)
end

"""Check archive identity and array metadata without decoding numeric values.

The returned member map contains only shape, dtype, and storage-order metadata.
Duplicate NPY member names are rejected by the ZIP directory reader. The
payload bytes are decompressed to validate each NPY boundary, but are not
interpreted as Float64 values or returned to the caller.
"""
function preflight_superrad_npz(path::AbstractString;
                                expected_sha256::AbstractString,
                                expected_members::Union{Nothing,AbstractDict}=nothing)
    occursin(r"^[0-9a-f]{64}$", expected_sha256) ||
        throw(Step3Error(:INVALID_IDENTITY, "SuperRad NPZ identity is not SHA-256"))
    isfile(path) || throw(Step3Error(:SUPERRAD_RESOURCE_UNAVAILABLE,
                                     "SuperRad NPZ archive is unavailable"))
    bytes = read(path)
    digest = bytes2hex(SHA.sha256(bytes))
    digest == expected_sha256 ||
        throw(Step3Error(:SUPERRAD_IDENTITY_MISMATCH,
                         "SuperRad NPZ archive digest differs"))
    members = _npz_zip_members(bytes)
    metadata = Dict{String,NamedTuple}()
    for (filename, payload) in members
        key = filename[1:end-4]
        info = _npy_metadata(payload; include_payload_sha256=false)
        metadata[key] = (shape=info.shape, descriptor=info.descriptor,
                         fortran_order=info.fortran_order)
    end
    if !isnothing(expected_members)
        Set(keys(metadata)) == Set(string(key) for key in keys(expected_members)) ||
            throw(Step3Error(:INVALID_SUPERRAD_NPZ,
                             "NPZ member names differ from the expected metadata schema"))
        for (key, expected) in expected_members
            member = metadata[string(key)]
            (expected isa NamedTuple && haskey(expected, :shape) &&
             haskey(expected, :descriptor)) ||
                throw(ArgumentError("expected NPZ members need shape and descriptor fields"))
            member.shape == Tuple(expected.shape) ||
                throw(Step3Error(:INVALID_SUPERRAD_NPZ,
                                 "NPZ member shape differs from its expected metadata"))
            member.descriptor == String(expected.descriptor) ||
                throw(Step3Error(:INVALID_SUPERRAD_NPZ,
                                 "NPZ member dtype differs from its expected metadata"))
        end
    end
    return (source_sha256=digest, members=metadata)
end
