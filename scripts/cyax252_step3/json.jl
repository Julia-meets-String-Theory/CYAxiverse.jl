mutable struct _Step3JSONCursor
    bytes::Vector{UInt8}
    position::Int
end

function _json_error(message::AbstractString, position::Int)
    throw(Step3Error(:INVALID_JSON, string(message, " at byte ", position)))
end

function _json_skip_space!(cursor::_Step3JSONCursor)
    bytes = cursor.bytes
    while cursor.position <= length(bytes) &&
          bytes[cursor.position] in (0x20, 0x09, 0x0a, 0x0d)
        cursor.position += 1
    end
    return nothing
end

function _json_expect!(cursor::_Step3JSONCursor, expected::UInt8)
    _json_skip_space!(cursor)
    cursor.position <= length(cursor.bytes) &&
        cursor.bytes[cursor.position] == expected ||
        _json_error(string("expected ", Char(expected)), cursor.position)
    cursor.position += 1
    return nothing
end

function _json_hex4!(cursor::_Step3JSONCursor)
    cursor.position + 3 <= length(cursor.bytes) ||
        _json_error("truncated Unicode escape", cursor.position)
    value = 0
    for _ in 1:4
        byte = cursor.bytes[cursor.position]
        cursor.position += 1
        digit = byte in UInt8('0'):UInt8('9') ? Int(byte - UInt8('0')) :
                byte in UInt8('a'):UInt8('f') ? Int(byte - UInt8('a')) + 10 :
                byte in UInt8('A'):UInt8('F') ? Int(byte - UInt8('A')) + 10 : -1
        digit >= 0 || _json_error("invalid Unicode escape", cursor.position - 1)
        value = 16 * value + digit
    end
    return value
end

function _json_write_codepoint(io::IO, codepoint::Int, cursor::_Step3JSONCursor)
    (0 <= codepoint <= 0x10ffff && !(0xd800 <= codepoint <= 0xdfff)) ||
        _json_error("invalid Unicode code point", cursor.position)
    write(io, Char(codepoint))
    return nothing
end

function _json_string!(cursor::_Step3JSONCursor)
    _json_expect!(cursor, UInt8('"'))
    io = IOBuffer()
    while cursor.position <= length(cursor.bytes)
        byte = cursor.bytes[cursor.position]
        cursor.position += 1
        if byte == UInt8('"')
            value = String(take!(io))
            isvalid(value) || _json_error("string is not valid UTF-8", cursor.position)
            return value
        elseif byte == UInt8('\\')
            cursor.position <= length(cursor.bytes) ||
                _json_error("truncated escape", cursor.position)
            escaped = cursor.bytes[cursor.position]
            cursor.position += 1
            if escaped == UInt8('"') || escaped == UInt8('\\') || escaped == UInt8('/')
                write(io, escaped)
            elseif escaped == UInt8('b')
                write(io, UInt8('\b'))
            elseif escaped == UInt8('f')
                write(io, UInt8('\f'))
            elseif escaped == UInt8('n')
                write(io, UInt8('\n'))
            elseif escaped == UInt8('r')
                write(io, UInt8('\r'))
            elseif escaped == UInt8('t')
                write(io, UInt8('\t'))
            elseif escaped == UInt8('u')
                codepoint = _json_hex4!(cursor)
                if 0xd800 <= codepoint <= 0xdbff
                    cursor.position + 1 <= length(cursor.bytes) &&
                        cursor.bytes[cursor.position] == UInt8('\\') &&
                        cursor.bytes[cursor.position + 1] == UInt8('u') ||
                        _json_error("high surrogate is missing its low surrogate",
                                    cursor.position)
                    cursor.position += 2
                    low = _json_hex4!(cursor)
                    0xdc00 <= low <= 0xdfff ||
                        _json_error("invalid low surrogate", cursor.position - 4)
                    codepoint = 0x10000 + ((codepoint - 0xd800) << 10) + (low - 0xdc00)
                end
                _json_write_codepoint(io, codepoint, cursor)
            else
                _json_error("invalid string escape", cursor.position - 1)
            end
        elseif byte < 0x20
            _json_error("unescaped control byte in string", cursor.position - 1)
        else
            write(io, byte)
        end
    end
    _json_error("unterminated string", cursor.position)
end

function _json_literal!(cursor::_Step3JSONCursor, token::String, value)
    final_position = cursor.position + ncodeunits(token) - 1
    final_position <= length(cursor.bytes) || _json_error("truncated literal", cursor.position)
    observed = String(cursor.bytes[cursor.position:final_position])
    observed == token || _json_error("invalid literal", cursor.position)
    cursor.position = final_position + 1
    return value
end

function _json_number!(cursor::_Step3JSONCursor)
    start = cursor.position
    bytes = cursor.bytes
    cursor.position <= length(bytes) && bytes[cursor.position] == UInt8('-') &&
        (cursor.position += 1)
    cursor.position <= length(bytes) || _json_error("truncated number", start)
    if bytes[cursor.position] == UInt8('0')
        cursor.position += 1
        cursor.position <= length(bytes) && bytes[cursor.position] in UInt8('0'):UInt8('9') &&
            _json_error("leading zero in number", start)
    else
        bytes[cursor.position] in UInt8('1'):UInt8('9') || _json_error("invalid number", start)
        while cursor.position <= length(bytes) &&
              bytes[cursor.position] in UInt8('0'):UInt8('9')
            cursor.position += 1
        end
    end
    # The frozen documents use exact JSON integers only. Decimal/exponent tokens
    # are rejected instead of passing through a binary float.
    if cursor.position <= length(bytes) &&
       bytes[cursor.position] in (UInt8('.'), UInt8('e'), UInt8('E'))
        _json_error("non-integer JSON number is outside the frozen schema", start)
    end
    return parse(BigInt, String(bytes[start:cursor.position - 1]))
end

function _json_value!(cursor::_Step3JSONCursor, depth::Int=0)
    depth <= 64 || _json_error("JSON nesting exceeds the frozen parser limit", cursor.position)
    _json_skip_space!(cursor)
    cursor.position <= length(cursor.bytes) || _json_error("expected a JSON value", cursor.position)
    byte = cursor.bytes[cursor.position]
    if byte == UInt8('"')
        return _json_string!(cursor)
    elseif byte == UInt8('{')
        cursor.position += 1
        object = Dict{String,Any}()
        _json_skip_space!(cursor)
        cursor.position <= length(cursor.bytes) && cursor.bytes[cursor.position] == UInt8('}') &&
            (cursor.position += 1; return object)
        while true
            _json_skip_space!(cursor)
            cursor.position <= length(cursor.bytes) && cursor.bytes[cursor.position] == UInt8('"') ||
                _json_error("object key must be a string", cursor.position)
            key = _json_string!(cursor)
            haskey(object, key) && _json_error("duplicate object key", cursor.position)
            _json_expect!(cursor, UInt8(':'))
            object[key] = _json_value!(cursor, depth + 1)
            _json_skip_space!(cursor)
            cursor.position <= length(cursor.bytes) ||
                _json_error("unterminated object", cursor.position)
            delimiter = cursor.bytes[cursor.position]
            cursor.position += 1
            delimiter == UInt8('}') && return object
            delimiter == UInt8(',') || _json_error("expected object comma or close", cursor.position - 1)
        end
    elseif byte == UInt8('[')
        cursor.position += 1
        array = Any[]
        _json_skip_space!(cursor)
        cursor.position <= length(cursor.bytes) && cursor.bytes[cursor.position] == UInt8(']') &&
            (cursor.position += 1; return array)
        while true
            push!(array, _json_value!(cursor, depth + 1))
            _json_skip_space!(cursor)
            cursor.position <= length(cursor.bytes) ||
                _json_error("unterminated array", cursor.position)
            delimiter = cursor.bytes[cursor.position]
            cursor.position += 1
            delimiter == UInt8(']') && return array
            delimiter == UInt8(',') || _json_error("expected array comma or close", cursor.position - 1)
        end
    elseif byte == UInt8('t')
        return _json_literal!(cursor, "true", true)
    elseif byte == UInt8('f')
        return _json_literal!(cursor, "false", false)
    elseif byte == UInt8('n')
        return _json_literal!(cursor, "null", nothing)
    else
        return _json_number!(cursor)
    end
end

function parse_step3_json(bytes::AbstractVector{UInt8}; max_bytes::Integer=64 * 1024 * 1024)
    length(bytes) <= max_bytes ||
        throw(Step3Error(:JSON_RESOURCE_LIMIT, "JSON input exceeds the frozen byte limit"))
    cursor = _Step3JSONCursor(Vector{UInt8}(bytes), 1)
    parsed = _json_value!(cursor)
    _json_skip_space!(cursor)
    cursor.position == length(cursor.bytes) + 1 ||
        _json_error("trailing bytes after JSON value", cursor.position)
    return parsed
end

function _canonical_json_string(io::IO, value::AbstractString)
    text = String(value)
    isvalid(text) || throw(ArgumentError("canonical JSON strings must be valid UTF-8"))
    write(io, UInt8('"'))
    for byte in codeunits(text)
        if byte == UInt8('"')
            write(io, "\\\"")
        elseif byte == UInt8('\\')
            write(io, "\\\\")
        elseif byte == UInt8('\b')
            write(io, "\\b")
        elseif byte == UInt8('\f')
            write(io, "\\f")
        elseif byte == UInt8('\n')
            write(io, "\\n")
        elseif byte == UInt8('\r')
            write(io, "\\r")
        elseif byte == UInt8('\t')
            write(io, "\\t")
        elseif byte < 0x20
            write(io, "\\u00", string(byte, base=16, pad=2))
        else
            write(io, byte)
        end
    end
    write(io, UInt8('"'))
    return nothing
end

function _canonical_json!(io::IO, value)
    if value === nothing
        write(io, "null")
    elseif value isa Bool
        write(io, value ? "true" : "false")
    elseif value isa AbstractString
        _canonical_json_string(io, value)
    elseif value isa Integer
        write(io, string(value))
    elseif value isa NamedTuple
        _canonical_json_object!(io, Dict{String,Any}(
            String(key) => getproperty(value, key) for key in keys(value)))
    elseif value isa AbstractDict
        all(key -> key isa AbstractString, keys(value)) ||
            throw(ArgumentError("canonical JSON object keys must be strings"))
        _canonical_json_object!(io, Dict{String,Any}(
            String(key) => item for (key, item) in value))
    elseif value isa AbstractVector || value isa Tuple
        write(io, UInt8('['))
        for index in eachindex(value)
            index == firstindex(value) || write(io, UInt8(','))
            _canonical_json!(io, value[index])
        end
        write(io, UInt8(']'))
    else
        throw(ArgumentError(string("unsupported canonical JSON value: ",
                                   nameof(typeof(value)))))
    end
    return nothing
end

function _canonical_json_object!(io::IO, object::AbstractDict{String})
    write(io, UInt8('{'))
    for (index, key) in enumerate(sort!(collect(keys(object))))
        index == 1 || write(io, UInt8(','))
        _canonical_json_string(io, key)
        write(io, UInt8(':'))
        _canonical_json!(io, object[key])
    end
    write(io, UInt8('}'))
    return nothing
end

function _canonical_json_bytes(value)
    io = IOBuffer()
    _canonical_json!(io, value)
    return take!(io)
end

function _json_object(value, label::AbstractString)
    value isa Dict{String,Any} ||
        throw(Step3Error(:INVALID_JSON_SCHEMA, string(label, " must be an object")))
    return value
end

function _json_string_value(value, label::AbstractString)
    value isa String ||
        throw(Step3Error(:INVALID_JSON_SCHEMA, string(label, " must be a string")))
    return value
end

function _json_integer(value, label::AbstractString)
    value isa BigInt ||
        throw(Step3Error(:INVALID_JSON_SCHEMA, string(label, " must be an integer")))
    return value
end
