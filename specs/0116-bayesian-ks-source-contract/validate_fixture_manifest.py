"""Validate the draft #116 interchange fixture and its cross-field contract."""
from __future__ import annotations

import argparse
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
import hashlib
import io
import json
import math
from pathlib import Path
import re
import sys

try:
    from jsonschema import Draft202012Validator, FormatChecker
    from jsonschema.exceptions import SchemaError
    from referencing import Registry
    from referencing.exceptions import Unresolvable
except ModuleNotFoundError:
    Draft202012Validator = None
    FormatChecker = None
    SchemaError = None
    Registry = None
    Unresolvable = None


ROOT = Path(__file__).resolve().parent
SCHEMA_PATH = ROOT / "interchange-v1.schema.json"
FIXTURE_PATH = ROOT / "fixture-manifest-v1.json"
CLAIMS_PATH = ROOT / "fixture-claims-v1.json"
POST_V1_CODE = "6df14e43b51c243784c6516e5dc0a22add28dc93"
PAPER_V1_SOURCE_URL = "https://arxiv.org/abs/2512.00144v1"
PAPER_V1_ARCHIVE_SHA256 = "e80d5707bd1da06d1312d44e0362941b66f9c8cc88d4a06962fbb7b1ef93a43b"
OWNER_DECISION_SCOPES = {
    "issuecomment-5556548484": ("github_issue_comment", "primary_archive_identity"),
    "I116-OD-0049": ("owner_decision", "companion_code_data_provenance"),
}
UNSUPPORTED_TARGETS = {
    "figures_17_18_numeric_posterior_values",
    "dimensionful_f_a_posterior_values",
    "dimensionful_m_a_posterior_values",
    "dimensionful_m_QCD_posterior_values",
}
UNIT_VOCABULARY = {"string units", "dimensionless", "GeV", "eV"}
EXPECTED_JACOBIAN_FACTOR = (
    "abs(det(d t / d theta_bar)) = product_i((H t)_i) / abs(det(H))"
)
EXPECTED_JACOBIAN_DERIVATIVE = (
    "det(d(t1,t2,t3)/d(theta_bar_1,theta_bar_2,theta_bar_3))"
)
EXPECTED_LOG_DENSITY = (
    "1/2 log(abs(det(M(t)))) + sum_i log((H t)_i) - log(abs(det(H)))"
)


class JSONInputError(Exception):
    """A coded, user-facing failure while reading a JSON input."""


class SchemaInputError(Exception):
    """A coded, user-facing failure while validating a JSON schema."""


def _unique_json_object(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON object key {key!r}")
        result[key] = value
    return result


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON constant {value}")


def _parse_json_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError(f"non-finite JSON number {value}")
    return parsed


def _parse_json_bytes(raw: bytes, source: str):
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as error:
        raise JSONInputError(f"N12: {source}: invalid UTF-8") from error
    try:
        return json.loads(
            text,
            object_pairs_hook=_unique_json_object,
            parse_constant=_reject_json_constant,
            parse_float=_parse_json_float,
        )
    except json.JSONDecodeError as error:
        raise JSONInputError(
            f"N12: {source}: invalid JSON at line {error.lineno}, column {error.colno}"
        ) from error
    except (ValueError, RecursionError) as error:
        raise JSONInputError(f"N12: {source}: {error}") from error


def load(path: Path):
    try:
        raw = path.read_bytes()
    except OSError as error:
        raise JSONInputError(f"N12: {path.name}: cannot read JSON input") from error
    return _parse_json_bytes(raw, path.name)


_CLAIMS_DIGEST_LINE = re.compile(
    r"^Canonical claims table: `fixture-claims-v1\.json` \(SHA-256: `([0-9a-f]{64})`\)\.$",
    re.MULTILINE,
)


def _fixture_inventory(value: object) -> tuple[list[str], dict[str, str], dict[str, object]]:
    """Return every JSON pointer, container type, and exact scalar claim."""
    paths: set[str] = set()
    containers: dict[str, str] = {}
    leaves: dict[str, object] = {}

    def visit(item: object, pointer: str) -> None:
        paths.add(pointer)
        if isinstance(item, dict):
            containers[pointer] = "object"
            for key, child in item.items():
                child_pointer = pointer + "/" + str(key).replace("~", "~0").replace("/", "~1")
                visit(child, child_pointer)
        elif isinstance(item, list):
            containers[pointer] = "array"
            for index, child in enumerate(item):
                visit(child, pointer + "/" + str(index))
        else:
            leaves[pointer] = item

    visit(value, "")
    return sorted(paths), dict(sorted(containers.items())), dict(sorted(leaves.items()))


def _canonical_json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _frozen_claim_errors(document: dict) -> list[str]:
    errors: list[str] = []
    try:
        raw = CLAIMS_PATH.read_bytes()
        table_digest = hashlib.sha256(raw).hexdigest()
        spec_text = (ROOT / "spec.md").read_text(encoding="utf-8")
        bound_digests = _CLAIMS_DIGEST_LINE.findall(spec_text)
        if len(bound_digests) != 1 or bound_digests[0] != table_digest:
            return ["N11: canonical claims table digest is missing, duplicated, or differs from spec.md"]
        table = _parse_json_bytes(raw, CLAIMS_PATH.name)
    except JSONInputError as error:
        return [str(error)]
    except (OSError, UnicodeDecodeError):
        return ["N11: canonical claims table or spec binding cannot be read"]

    claims = table.get("claims") if isinstance(table, dict) else None
    path_inventory = table.get("path_inventory") if isinstance(table, dict) else None
    container_types = table.get("container_types") if isinstance(table, dict) else None
    allowlisted = table.get("allowlisted_numeric_observable_paths") if isinstance(table, dict) else None
    if (not isinstance(table, dict) or table.get("schema_version") != "2.0.0"
            or table.get("fixture_id") != document.get("fixture_id")
            or not isinstance(claims, dict) or not claims
            or list(claims) != sorted(claims)):
        return ["N11: canonical claims table has an invalid header or noncanonical path order"]
    if (not isinstance(path_inventory, list)
            or any(not isinstance(pointer, str) for pointer in path_inventory)
            or path_inventory != sorted(set(path_inventory))):
        return ["N11: canonical claims table has an invalid or noncanonical JSON path inventory"]
    if (not isinstance(container_types, dict)
            or list(container_types) != sorted(container_types)
            or any(kind not in {"object", "array"} for kind in container_types.values())):
        return ["N11: canonical claims table has invalid or noncanonical container types"]
    # This candidate freezes every observable value exactly. No numeric value
    # path is exempted from the claims table.
    if allowlisted != []:
        return ["N11: this candidate has no allowlisted numeric observable paths"]

    actual_paths, actual_containers, actual_leaves = _fixture_inventory(document)
    if path_inventory != actual_paths:
        errors.append("N11: fixture JSON paths differ from the canonical inventory")
    if _canonical_json(container_types) != _canonical_json(actual_containers):
        errors.append("N11: fixture container types differ from the canonical inventory")
    if set(claims) != set(actual_leaves):
        errors.append("N11: canonical claims must bind every scalar JSON path exactly")
    for pointer, expected in claims.items():
        if pointer not in actual_leaves:
            continue
        try:
            matches = _canonical_json(actual_leaves[pointer]) == _canonical_json(expected)
        except (TypeError, ValueError):
            matches = False
        if not matches:
            errors.append(f"N11: frozen claim differs from the canonical table: {pointer}")
    return errors


def build_schema_validator(schema: dict):
    if Draft202012Validator is None or FormatChecker is None or Registry is None:
        raise RuntimeError("N10: jsonschema is required for schema-active validation")
    try:
        Draft202012Validator.check_schema(schema)
    except SchemaError as error:
        raise SchemaInputError("N10: invalid JSON schema") from error
    return Draft202012Validator(
        schema,
        format_checker=FormatChecker(),
        registry=Registry(),
    )


def _reference_parts(reference: dict) -> tuple[Path, str | None]:
    raw = reference.get("path")
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("reference path is blank or not a string")
    raw_path, marker, fragment = raw.partition("#")
    if marker and (not fragment or "#" in fragment):
        raise ValueError("reference fragment is malformed")
    root = ROOT.resolve()
    path = (ROOT / raw_path).resolve(strict=True)
    path.relative_to(root)
    if not path.is_file():
        raise ValueError("reference path is not a file")
    return path, fragment if marker else None


def _reference_path(reference: dict):
    return _reference_parts(reference)[0]


def _reference_bytes(reference: dict) -> bytes:
    path, fragment = _reference_parts(reference)
    content = path.read_bytes()
    if fragment is None:
        return content
    if reference.get("id") != "draft-spec-R003" or fragment != "R-003":
        raise ValueError("only the named R-003 spec fragment is supported")
    return _r003_section_bytes(content)


def _r003_section_bytes(content: bytes) -> bytes:
    text = content.decode("utf-8")
    if any(character in text for character in "\v\f\x1c\x1d\x1e\x85\u2028\u2029"):
        raise ValueError("unsupported line separator in spec.md")
    if "<!--" in text or "-->" in text:
        raise ValueError("HTML comments are not allowed in spec.md")
    lines = text.splitlines(keepends=True)
    title = "R-003 Measure and coordinate conventions"
    section_heading = re.compile(r"^ {0,3}### R-003 Measure and coordinate conventions[ \t]*$")
    atx_heading = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.+?)[ \t]*$")
    setext_heading = re.compile(r"^ {0,3}(=+|-+)[ \t]*$")
    raw_html = re.compile(r"^ {0,3}<")
    fence_open = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
    fence_close = re.compile(r"^ {0,3}(`{3,}|~{3,})[ \t]*$")
    section_starts: list[int] = []
    heading_indexes: list[int] = []
    outside_fence: dict[int, str] = {}
    fence: tuple[str, int] | None = None
    for index, line in enumerate(lines):
        source_line = line.rstrip("\r\n")
        if fence is not None:
            closing = fence_close.match(source_line)
            if (closing is not None and closing.group(1)[0] == fence[0]
                    and len(closing.group(1)) >= fence[1]):
                fence = None
            continue
        if raw_html.match(source_line):
            raise ValueError("raw HTML blocks are not allowed in spec.md")
        opening = fence_open.match(source_line)
        if opening is not None:
            marker, info = opening.groups()
            if marker[0] != "`" or "`" not in info:
                fence = (marker[0], len(marker))
                continue
        outside_fence[index] = source_line
        atx = atx_heading.match(source_line)
        if atx is not None:
            marker, heading_text = atx.groups()
            heading_text = re.sub(r"[ \t]+#+[ \t]*$", "", heading_text)
            if " ".join(heading_text.split()) == title:
                if not section_heading.match(source_line):
                    raise ValueError("R-003 heading form is ambiguous")
                section_starts.append(index)
            if len(marker) <= 3:
                heading_indexes.append(index)
        if setext_heading.match(source_line) and index - 1 in outside_fence:
            previous = outside_fence[index - 1]
            if previous.strip() and atx_heading.match(previous) is None:
                if " ".join(previous.split()) == title:
                    raise ValueError("R-003 heading form is ambiguous")
                heading_indexes.append(index - 1)
    if not section_starts:
        raise ValueError("R-003 heading is missing")
    if len(section_starts) != 1:
        raise ValueError("R-003 heading is ambiguous")
    start = section_starts[0]
    end = next((index for index in heading_indexes if index > start), len(lines))
    return "".join(lines[start:end]).encode("utf-8")


def _contract_references(document: dict, *, reference_reader=None) -> tuple[dict, list[str]]:
    if reference_reader is None:
        reference_reader = _reference_bytes
    errors: list[str] = []
    refs = document.get("contract_references")
    if not isinstance(refs, list):
        return {}, ["N9: contract_references must be an array"]
    refs_by_id: dict[str, dict] = {}
    for ref in refs:
        if not isinstance(ref, dict) or not isinstance(ref.get("id"), str):
            errors.append("N9: contract reference requires a string id")
            continue
        ref_id = ref["id"]
        if ref_id in refs_by_id:
            errors.append(f"N9: duplicate contract reference id: {ref_id}")
            continue
        refs_by_id[ref_id] = ref
        try:
            reference_bytes = reference_reader(ref)
        except (OSError, UnicodeError, ValueError, TypeError):
            errors.append(f"N9: contract reference cannot be read, decoded, or resolved: {ref.get('path')}")
            continue
        digest = ref.get("sha256")
        if not isinstance(digest, str) or hashlib.sha256(reference_bytes).hexdigest() != digest:
            errors.append(f"N9: contract reference digest mismatch: {ref.get('path')}")
    return refs_by_id, errors


def _bound_source_manifest(document: dict, refs_by_id: dict, source_manifest_reader=None) -> dict | None:
    reference = refs_by_id.get("source-manifest-v1")
    if reference is None:
        return None
    if source_manifest_reader is None:
        source_manifest_reader = load
    try:
        return source_manifest_reader(_reference_path(reference))
    except JSONInputError:
        raise
    except (OSError, ValueError, TypeError):
        return None


def _is_bound_paper_v1_archive_record(item: object, source: object) -> bool:
    if not isinstance(item, dict) or not isinstance(source, dict):
        return False
    paper = source.get("paper")
    if not isinstance(paper, dict):
        return False
    return (
        item.get("role") == "paper_v1"
        and item.get("uri") == PAPER_V1_SOURCE_URL == paper.get("source_url")
        and item.get("revision") == "v1"
        and item.get("artifact_sha256") == PAPER_V1_ARCHIVE_SHA256 == paper.get("archive_sha256")
        and "tree_sha" not in item
    )


def source_manifest_supports_historical_replay(document: dict) -> bool:
    refs_by_id, errors = _contract_references(document)
    if errors:
        return False
    source = _bound_source_manifest(document, refs_by_id)
    if not isinstance(source, dict):
        return False
    companion = source.get("companion_repository")
    if not isinstance(companion, dict):
        return False
    return (
        companion.get("paper_v1_code_revision") is not None
        and companion.get("paper_v1_code_revision_status") != "owner_confirmed_no_v1_code"
        and companion.get("data_snapshot") is not None
        and companion.get("data_snapshot_status")
        != "not_found_in_approved_archive_or_public_git_history"
    )


def _owner_decision_allowlist(source: object) -> dict[str, dict]:
    if not isinstance(source, dict):
        return {}
    paper = source.get("paper")
    companion = source.get("companion_repository")
    if not isinstance(paper, dict) or not isinstance(companion, dict):
        return {}
    owner_direction = companion.get("owner_direction")
    history_evidence = companion.get("history_evidence")
    if not isinstance(owner_direction, dict) or not isinstance(history_evidence, dict):
        return {}

    approval_url = paper.get("owner_approval_url")
    owner_decision_id = owner_direction.get("owner_decision_id")
    if (not isinstance(approval_url, str)
            or not approval_url.endswith("#issuecomment-5556548484")
            or owner_decision_id != "I116-OD-0049"
            or history_evidence.get("owner_direction_decision_id") != owner_decision_id):
        return {}

    records = source.get("owner_decision_records")
    if not isinstance(records, list) or len(records) != len(OWNER_DECISION_SCOPES):
        return {}
    by_id: dict[str, dict] = {}
    expected_sources = {
        "issuecomment-5556548484": approval_url,
        "I116-OD-0049": owner_decision_id,
    }
    for record in records:
        if not isinstance(record, dict):
            return {}
        decision_id = record.get("decision_id")
        if not isinstance(decision_id, str) or decision_id in by_id:
            return {}
        expected = OWNER_DECISION_SCOPES.get(decision_id)
        if expected is None:
            return {}
        record_kind, action = expected
        if (record.get("record_kind") != record_kind
                or record.get("source_reference") != expected_sources[decision_id]
                or record.get("bound_contract_reference_id") != "source-manifest-v1"
                or record.get("authorized_contract_actions") != [action]):
            return {}
        by_id[decision_id] = record
    return by_id if set(by_id) == set(OWNER_DECISION_SCOPES) else {}


def _owner_binding_resolves(
    binding: object,
    refs_by_id: dict,
    source: object,
    required_action: str,
) -> bool:
    if not isinstance(binding, dict):
        return False
    decision_id = binding.get("decision_id")
    reference_id = binding.get("contract_reference_id")
    reference = refs_by_id.get(reference_id) if isinstance(reference_id, str) else None
    if (not isinstance(decision_id, str) or not decision_id.strip()
            or reference_id != "source-manifest-v1" or reference is None):
        return False
    try:
        path = _reference_path(reference)
    except (OSError, ValueError, TypeError):
        return False
    if hashlib.sha256(path.read_bytes()).hexdigest() != reference.get("sha256"):
        return False
    record = _owner_decision_allowlist(source).get(decision_id)
    return bool(
        record is not None
        and record.get("bound_contract_reference_id") == reference_id
        and required_action in record.get("authorized_contract_actions", [])
    )


def _normalized_role_tokens(value: object) -> list[str]:
    if not isinstance(value, str):
        return []
    separated = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", value)
    tokens = re.findall(
        r"papers?|v1|version|implementation|software|source|code|[a-z]+|[0-9]+",
        separated.lower(),
    )
    return ["paper" if token == "papers" else token for token in tokens]


def _is_paper_v1_code_role(role: object) -> bool:
    tokens = _normalized_role_tokens(role)
    version_one = (
        "v1" in tokens
        or ("version" in tokens and "1" in tokens)
        or any(left == "v" and right == "1" for left, right in zip(tokens, tokens[1:]))
    )
    code_words = {"code", "implementation", "source", "software"}
    return "paper" in tokens and version_one and bool(set(tokens) & code_words)


def _is_plot_locator(value: object) -> bool:
    if not isinstance(value, str):
        return False
    return re.search(r"(?:^|[^a-z])fig(?:ure)?s?(?=$|[^a-z])", value, re.IGNORECASE) is not None


def _fixed_geometry_record_count(geometry: dict) -> int:
    records = geometry.get("records")
    if isinstance(records, list):
        return len(records)
    return int(isinstance(geometry.get("triangulation"), dict)
               and isinstance(geometry.get("calabi_yau"), dict))


def validate(document: dict, validator=None, *, check_claims: bool = True,
             source_manifest_reader=None) -> list[str]:
    errors: list[str] = []

    def reject(code: str, message: str) -> None:
        errors.append(f"{code}: {message}")

    if not isinstance(document, dict):
        return ["N10: fixture must be an object"]

    if validator is not None:
        schema_errors = list(validator.iter_errors(document))
        errors.extend(
            f"N10: schema {'/'.join(str(part) for part in error.absolute_path) or '<root>'}: {error.message}"
            for error in schema_errors
        )

    required_root = {
        "claim_scope", "membership", "contract_references", "measure",
        "expected_observables", "source_revisions", "data_artifacts", "geometry",
    }
    if not required_root.issubset(document):
        return errors + ["N10: fixture is missing required top-level contract fields"]

    # N11: the entire fixture tree is immutable until the canonical table and
    # governing spec are revised and reviewed together.
    if check_claims:
        errors.extend(_frozen_claim_errors(document))

    refs_by_id, reference_errors = _contract_references(document)
    errors.extend(reference_errors)

    # N1: this fixture has a paper label and a separate, uncertified witness;
    # neither can be promoted to historical FRST105 identity.
    geometry = document.get("geometry", {})
    geometry = geometry if isinstance(geometry, dict) else {}
    triangulation = geometry.get("triangulation", {})
    triangulation = triangulation if isinstance(triangulation, dict) else {}
    witness = geometry.get("equation_compatible_witness", {})
    witness = witness if isinstance(witness, dict) else {}
    basis = document.get("basis", {})
    basis = basis if isinstance(basis, dict) else {}
    witness_basis = basis.get("witness_basis_map", {})
    witness_basis = witness_basis if isinstance(witness_basis, dict) else {}
    if (triangulation.get("height_vector") is not None
            or triangulation.get("identity_status") != "paper_label_only"
            or triangulation.get("companion_mapping_status") != "unverified"
            or witness.get("historical_attribution_status") != "unknown"
            or witness.get("search_coverage_status") != "uncertified"
            or witness_basis.get("historical_crosswalk_status") != "unknown"
            or witness.get("reconstructed_heights_point_order")
            != ["origin", "P1", "P2", "P3", "P4", "P5", "P6", "P7"]):
        reject("N1", "witness evidence cannot establish historical FRST105 heights, attribution, or crosswalk")

    # N2: bind the negative source finding and keep exact paper identity on the
    # approved archive record; no Git revision can claim exact paper-v1 code.
    try:
        source = _bound_source_manifest(document, refs_by_id, source_manifest_reader)
    except JSONInputError as error:
        errors.append(str(error))
        return errors
    companion = source.get("companion_repository", {}) if isinstance(source, dict) else {}
    no_v1_code = (
        isinstance(companion, dict)
        and companion.get("paper_v1_code_revision") is None
        and companion.get("paper_v1_code_revision_status") == "owner_confirmed_no_v1_code"
    )
    no_data = (
        isinstance(companion, dict)
        and companion.get("data_snapshot") is None
        and companion.get("data_snapshot_status")
        == "not_found_in_approved_archive_or_public_git_history"
    )
    if not (no_v1_code and no_data):
        reject("N2", "bound source manifest must retain the no-v1-code and no-data findings")
    revisions = document.get("source_revisions", [])
    if not isinstance(revisions, list):
        revisions = []
    paper_v1_records = [item for item in revisions if isinstance(item, dict)
                        and item.get("role") == "paper_v1_companion_code_revision"]
    if (len(paper_v1_records) != 1
            or paper_v1_records[0].get("revision_status") != "owner_confirmed_no_v1_code"
            or any(field in paper_v1_records[0]
                   for field in ("revision", "tree_sha", "artifact_sha256"))):
        reject("N2", "paper-v1 companion code absence must have no revision, tree, or digest identity")
    exact_paper_records = [item for item in revisions if isinstance(item, dict)
                           and item.get("revision_status") == "exact_paper_v1"]
    if (len(exact_paper_records) != 1
            or not _is_bound_paper_v1_archive_record(exact_paper_records[0], source)):
        reject("N2", "exact_paper_v1 may identify only the approved paper archive record")
    post_v1_records = [item for item in revisions if isinstance(item, dict)
                       and item.get("revision") == POST_V1_CODE]
    if (len(post_v1_records) != 1
            or post_v1_records[0].get("role") != "owner_directed_post_v1_comparison_code"
            or post_v1_records[0].get("revision_status") != "post_v1_code_candidate"):
        reject("N2", "6df14e43 must remain the single post-v1 comparison reference")
    for item in revisions:
        if not isinstance(item, dict):
            continue
        revision = item.get("revision")
        role = item.get("role")
        revision_status = item.get("revision_status")
        role_words = set(_normalized_role_tokens(role))
        code_role = bool(role_words & {"code", "implementation", "source", "software"})
        paper_v1_code_role = _is_paper_v1_code_role(role)
        historical_run_code_role = {"historical", "run", "code"}.issubset(role_words)
        if historical_run_code_role or revision_status == "exact_historical_run_code":
            reject("N2", "no source revision may claim exact historical-run code while the bound manifest records no v1 code")
        if (revision_status == "exact_paper_v1"
                and not _is_bound_paper_v1_archive_record(item, source)):
            reject("N2", "exact_paper_v1 is reserved for the approved archive, never a Git revision")
        if (paper_v1_code_role
                and (revision is not None
                     or revision_status != "owner_confirmed_no_v1_code")):
            reject("N2", "no source revision may claim a paper-v1 code role while the bound manifest records no v1 code")
        if (isinstance(revision, str) and revision.startswith(POST_V1_CODE[:8])
                and code_role
                and (_is_paper_v1_code_role(role) or role == "historical_run_code"
                     or revision_status == "exact_paper_v1"
                     or revision_status == "exact_historical_run_code")):
            reject("N2", "6df14e43 is post-v1 comparison code, not paper-v1 or historical run code")
    artifacts = document.get("data_artifacts", [])
    if not isinstance(artifacts, list):
        artifacts = []
    if any(isinstance(item, dict) and item.get("status") == "present" for item in artifacts):
        reject("N2", "source manifest identifies no historical data snapshot; no data artifact may be marked present")

    # N3: unsupported paper targets have no values under any evidence status.
    observables = document.get("expected_observables", [])
    if not isinstance(observables, list):
        observables = []
    for observable in observables:
        if not isinstance(observable, dict):
            continue
        name = observable.get("name", "<unnamed>")
        target_role = observable.get("target_role")
        evidence_status = observable.get("evidence_status")
        unsupported = (
            (isinstance(name, str) and name in UNSUPPORTED_TARGETS)
            or (isinstance(target_role, str)
                and target_role in {"unsupported_target", "unavailable_target"})
            or (isinstance(evidence_status, str)
                and evidence_status in {"unsupported", "not_available"})
        )
        if unsupported and observable.get("value") is not None:
            reject("N3", f"{name}: unsupported or unavailable paper target must remain null")
        reproduction = observable.get("reproduction")
        if isinstance(reproduction, dict):
            kind = reproduction.get("kind")
            if isinstance(kind, str) and "replay" in kind and _is_plot_locator(reproduction.get("evidence_locator")):
                reject("N3", f"{name}: a plot locator cannot establish any replay")

    # N4: choices and acceptance need a real, hash-bound Owner decision.
    measure = document.get("measure", {})
    measure = measure if isinstance(measure, dict) else {}
    normalization = measure.get("normalization", {})
    normalization = normalization if isinstance(normalization, dict) else {}
    norm_status = normalization.get("status")
    adopted = normalization.get("adopted_convention")
    norm_binding = normalization.get("owner_decision_binding")
    if norm_status == "source_conflict" and adopted is not None:
        reject("N4", "source_conflict cannot carry an adopted normalization convention")
    if adopted is not None and not _owner_binding_resolves(
            norm_binding, refs_by_id, source, "normalization_choice"):
        reject("N4", "an adopted normalization convention requires a bound Owner decision")
    if norm_status == "resolved" and not _owner_binding_resolves(
            norm_binding, refs_by_id, source, "normalization_choice"):
        reject("N4", "resolved normalization requires a bound Owner decision")
    if document.get("status") == "owner_accepted" and not _owner_binding_resolves(
            document.get("owner_decision_binding"), refs_by_id, source,
            "fixture_acceptance"):
        reject("N4", "owner_accepted fixture status requires a bound Owner decision")

    # N5: this named fixture represents one fixed geometry, never an ensemble.
    membership = document.get("membership", {})
    membership = membership if isinstance(membership, dict) else {}
    geometry_count = _fixed_geometry_record_count(geometry)
    if (document.get("claim_scope") != "selected_fixed_geometry"
            or membership.get("unit_kind") != "fixed_geometry"):
        reject("N5", "this fixture must retain selected_fixed_geometry scope and fixed_geometry unit kind")
    if membership.get("count") != geometry_count:
        reject("N5", f"membership count must equal geometry record count ({geometry_count})")

    # N6: enforce typed, nonblank Jacobian fields and the printed chart formula.
    jacobians = measure.get("jacobians", [])
    if not isinstance(jacobians, list) or not jacobians:
        reject("N6", "at least one typed Jacobian record is required")
        jacobians = []
    for index, jacobian in enumerate(jacobians):
        if not isinstance(jacobian, dict):
            reject("N6", f"Jacobian {index} must be an object")
            continue
        string_fields = ("route", "factor", "factor_derivative", "source_locator", "status")
        arrays = ("from_coordinates", "to_coordinates")
        if (any(not isinstance(jacobian.get(key), str) or not jacobian[key].strip()
                for key in string_fields)
                or any(not isinstance(jacobian.get(key), list) or not jacobian[key]
                       or any(not isinstance(value, str) or not value.strip()
                              for value in jacobian[key]) for key in arrays)):
            reject("N6", f"Jacobian {index} fields must be typed and nonblank")
        if jacobian.get("factor") != EXPECTED_JACOBIAN_FACTOR:
            reject("N6", f"Jacobian {index} must store the inverse-map density multiplier")
        if jacobian.get("factor_derivative") != EXPECTED_JACOBIAN_DERIVATIVE:
            reject("N6", f"Jacobian {index} must name det(dt/dtheta_bar), not the forward derivative")
    chart = measure.get("chart", {})
    chart = chart if isinstance(chart, dict) else {}
    if chart.get("det_H") != -1:
        reject("N6", "the printed G2 chart has det(H) = -1")
    if (chart.get("log_density_wrt_d_theta_bar") != EXPECTED_LOG_DENSITY
            or "- log(abs(det H))" not in str(measure.get("density_formula", ""))):
        reject("N6", "the chart density must retain the complete Eq. III.2 Jacobian term")

    # N7: both paper likelihood definitions and their typed constants are part
    # of this fixture contract.
    paper_inputs = document.get("paper_inputs", {})
    paper_inputs = paper_inputs if isinstance(paper_inputs, dict) else {}
    likelihoods = paper_inputs.get("reported_likelihoods", [])
    if not isinstance(likelihoods, list):
        likelihoods = []
    by_id = {
        item["id"]: item for item in likelihoods
        if isinstance(item, dict) and isinstance(item.get("id"), str)
    }
    required_likelihoods = {
        "V.2-nearest-prime-divisor-volume": {
            "selection_rule": str,
            "tau_QCD_center_string_units": 40,
            "tau_QCD_width_string_units": 5,
        },
        "V.3-fixed-qcd-host-likelihood": {
            "m_QCD_center_microelectronvolts": 6,
            "log10_mass_ratio_width": 0.5,
            "tau_QCD_center_string_units": 40,
            "tau_QCD_width_string_units": 5,
        },
    }
    for likelihood_id, required_params in required_likelihoods.items():
        item = by_id.get(likelihood_id)
        params = item.get("parameters") if isinstance(item, dict) else None
        if not isinstance(item, dict) or not isinstance(params, dict):
            reject("N7", f"required paper likelihood {likelihood_id} is missing or untyped")
            continue
        if item.get("status") != "paper_reported_definition":
            reject("N7", f"{likelihood_id} must retain its paper-reported definition status")
        for key, expected in required_params.items():
            value = params.get(key)
            valid = isinstance(value, expected) if isinstance(expected, type) else value == expected
            if isinstance(expected, type) and expected is int:
                valid = type(value) is int
            if isinstance(expected, float):
                valid = type(value) in (int, float) and value == expected
            if not valid:
                reject("N7", f"{likelihood_id} parameter {key} must retain its source-defined typed value")

    # N8: units are controlled and volume values use the paper's string units.
    coordinate_conventions = measure.get("coordinate_conventions", {})
    coordinate_conventions = coordinate_conventions if isinstance(coordinate_conventions, dict) else {}
    if coordinate_conventions.get("geometric_volume_units") != "string units":
        reject("N8", "geometric_volume_units must use the controlled value 'string units'")
    for observable in observables:
        if not isinstance(observable, dict):
            continue
        units = observable.get("units")
        if units is not None and (not isinstance(units, str) or units not in UNIT_VOCABULARY):
            reject("N8", f"{observable.get('name', '<unnamed>')}: units are outside the controlled vocabulary")
        observable_name = observable.get("name")
        if (isinstance(observable_name, str)
                and observable_name in {"calabi_yau_volume", "prime_toric_divisor_volumes"}
                and units != "string units"):
            reject("N8", f"{observable.get('name')}: geometric volumes must use string units")

    # N9: cross-references resolve by ID and to files inside this fixture root.
    support_id = witness.get("supporting_contract_reference")
    if not isinstance(support_id, str) or support_id not in refs_by_id:
        reject("N9", "supporting_contract_reference must resolve to a contract reference ID")
    finite_reference = membership.get("finite_ensemble_reference")
    if isinstance(finite_reference, dict):
        try:
            finite_path = _reference_path(finite_reference)
        except (OSError, ValueError, TypeError):
            finite_path = None
        matches = []
        if finite_path is not None:
            for ref in refs_by_id.values():
                try:
                    reference_path = _reference_path(ref)
                except (OSError, ValueError, TypeError):
                    continue
                if (reference_path == finite_path
                        and ref.get("sha256") == finite_reference.get("sha256")):
                    matches.append(ref)
        if not matches:
            reject("N9", "finite_ensemble_reference must bind a matching local contract reference and digest")

    # Historical replay checks are fail-closed and remain independent of the
    # status/label assigned to a target.
    for observable in observables:
        if not isinstance(observable, dict) or observable.get("evidence_status") != "reproduced":
            continue
        reproduction = observable.get("reproduction")
        if not isinstance(reproduction, dict):
            reject("N2", f"{observable.get('name')}: reproduced status requires a reproduction record")
            continue
        if reproduction.get("kind") != "historical_run_replay":
            continue
        if not source_manifest_supports_historical_replay(document):
            reject("N2", f"{observable.get('name')}: bound source manifest has no paper-v1 code/data")
        binding = reproduction.get("historical_run_binding")
        if not isinstance(binding, dict):
            reject("N2", f"{observable.get('name')}: historical replay lacks an input/run binding")
            continue
        historical_code = any(
            isinstance(item, dict)
            and item.get("revision") == binding.get("code_revision")
            and item.get("role") == "historical_run_code"
            and item.get("revision_status") == "exact_historical_run_code"
            for item in revisions
        )
        if not historical_code:
            reject("N2", f"{observable.get('name')}: historical replay lacks exact historical-run code")
        by_artifact = {item.get("id"): item for item in artifacts if isinstance(item, dict)}
        for item in binding.get("data_artifacts", []):
            source_artifact = by_artifact.get(item.get("id")) if isinstance(item, dict) else None
            if (not isinstance(source_artifact, dict)
                    or source_artifact.get("sha256") != item.get("sha256")
                    or source_artifact.get("status") != "present"
                    or source_artifact.get("artifact_role") not in {
                        "historical_chain", "historical_analysis_data"
                    }
                    or not source_artifact.get("path_in_source")):
                reject("N2", f"{observable.get('name')}: historical data artifact is not source-identified and present")
        if not binding.get("data_artifacts"):
            reject("N2", f"{observable.get('name')}: historical replay has no bound chain or analysis data")

    return errors


def self_test(fixture: dict, validator) -> int:
    cases: list[tuple[str, str, dict, bool]] = []

    def changed(label: str, code: str, mutate, *, check_claims: bool = True) -> None:
        sample = deepcopy(fixture)
        mutate(sample)
        cases.append((label, code, sample, check_claims))

    changed("M1 witness attribution promoted", "N1", lambda d: d["geometry"]["equation_compatible_witness"].__setitem__("historical_attribution_status", "verified"))

    def m2(d):
        d["geometry"]["triangulation"]["height_vector"] = list(d["geometry"]["equation_compatible_witness"]["reconstructed_heights"])
        d["geometry"]["triangulation"]["identity_status"] = "identified"
        d["geometry"]["triangulation"]["companion_mapping_status"] = "verified"
    changed("M2 witness heights promoted to historical triangulation", "N1", m2)
    changed("M3 witness basis promoted to historical crosswalk", "N1", lambda d: d["basis"]["witness_basis_map"].__setitem__("historical_crosswalk_status", "verified"))

    def m4(d):
        item = next(x for x in d["source_revisions"] if x["role"] == "paper_v1_companion_code_revision")
        item["revision"] = POST_V1_CODE
        item["revision_status"] = "exact_paper_v1"
    changed("M4 post-v1 commit assigned as paper-v1 code", "N2", m4)

    def m4b(d):
        item = next(x for x in d["source_revisions"] if x["role"] == "owner_directed_post_v1_comparison_code")
        item["role"] = "historical_run_code"
        item["revision_status"] = "exact_historical_run_code"
    changed("M4b post-v1 comparison commit assigned as historical run code", "N2", m4b)

    def n2_review_exact(d):
        historical = deepcopy(next(
            x for x in d["source_revisions"]
            if x["role"] == "last_public_tree_before_paper_v1"
        ))
        historical.update(role="historical_run_code", revision_status="exact_historical_run_code")
        d["source_revisions"].append(historical)
    changed("review-02 N2 analyst reproduction: pre-v1 tree relabelled as exact historical code", "N2", n2_review_exact)

    def n2_review_variant(d):
        historical = next(
            x for x in d["source_revisions"]
            if x["role"] == "last_public_tree_before_paper_v1"
        )
        historical["revision_status"] = "exact_historical_run_code"
    changed("review-02 N2 variant: exact historical-code status on the pre-v1 tree role", "N2", n2_review_variant)

    def n2_review03_exact_paper_code(d):
        historical = deepcopy(next(
            x for x in d["source_revisions"]
            if x["role"] == "last_public_tree_before_paper_v1"
        ))
        historical.update(role="companion_code", revision_status="exact_paper_v1")
        d["source_revisions"].append(historical)
    changed("review-03 N2 analyst reproduction: pre-v1 Git commit relabelled exact_paper_v1 companion code", "N2", n2_review03_exact_paper_code)

    def n2_review03_exact_code_variant(d):
        comparison = deepcopy(next(
            x for x in d["source_revisions"]
            if x["role"] == "owner_directed_post_v1_comparison_code"
        ))
        comparison.update(role="companion_code", revision_status="exact_paper_v1")
        d["source_revisions"].append(comparison)
    changed("review-03 N2 variant: post-v1 Git commit assigned exact_paper_v1 companion-code status", "N2", n2_review03_exact_code_variant)

    def n2_review03_missing_tree(d):
        absent = next(
            x for x in d["source_revisions"]
            if x["role"] == "paper_v1_companion_code_revision"
        )
        absent["tree_sha"] = "d48b5ae6ccaf4da77839da5a589b4dc3e20fa07e"
    changed("review-03 N2 analyst reproduction: missing-code record gains a concrete tree identity", "N2", n2_review03_missing_tree)

    def n2_review03_missing_identity_variant(d):
        absent = next(
            x for x in d["source_revisions"]
            if x["role"] == "paper_v1_companion_code_revision"
        )
        absent["revision"] = "7df40f2d5093e40fee530eee309b26a217002265"
        absent["artifact_sha256"] = "a" * 64
    changed("review-03 N2 variant: missing-code record gains revision and digest identities", "N2", n2_review03_missing_identity_variant)

    def n2_compact_paperv1_role(d):
        historical = deepcopy(next(
            x for x in d["source_revisions"]
            if x["role"] == "last_public_tree_before_paper_v1"
        ))
        historical.update(role="paperv1-code", revision_status="owner_confirmed_no_v1_code")
        d["source_revisions"].append(historical)
    changed(
        "review-02 N2 role variant: paperv1-code cannot identify a public tree as paper-v1 code",
        "N2",
        n2_compact_paperv1_role,
        check_claims=False,
    )

    paper_v1_role_probes = (
        "PaperV1Code", "paperv1code", "paper_v_1_code", "paper-version-1-code",
        "v1-paper-code", "papers-v1-code", "paper-v1-implementation",
        "paper-v1-source", "paper_v1_software",
    )
    for role_probe in paper_v1_role_probes:
        def paper_v1_role_variant(d, role=role_probe):
            historical = deepcopy(next(
                x for x in d["source_revisions"]
                if x["role"] == "last_public_tree_before_paper_v1"
            ))
            historical["role"] = role
            d["source_revisions"].append(historical)
        changed(
            f"review-03 paper-v1 role wording {role_probe}",
            "N2",
            paper_v1_role_variant,
            check_claims=False,
        )

    def review04_redirect_draft_spec(d):
        reference = next(x for x in d["contract_references"] if x["id"] == "draft-spec-R003")
        reference["path"] = "plan.md"
        reference["sha256"] = hashlib.sha256((ROOT / "plan.md").read_bytes()).hexdigest()
    changed("review-04 draft-spec reference redirected to plan.md", "N11", review04_redirect_draft_spec)

    def review04_expand_addendum_claim(d):
        reference = next(
            x for x in d["contract_references"]
            if x["id"] == "owner-accepted-remaining-source-addendum"
        )
        reference["sections"] = ["Owner acceptance of historical replay"]
        reference["purpose"] = "Binds verified historical FRST105 replay."
    changed("review-04 addendum sections and purpose expanded", "N11", review04_expand_addendum_claim)

    changed(
        "review-04 nonexistent Owner binding added to draft",
        "N11",
        lambda d: d.__setitem__("owner_decision_binding", {
            "decision_id": "I116-NO-SUCH-DECISION",
            "contract_reference_id": "draft-spec-R003",
        }),
    )
    changed(
        "review-04 nested fixture path added",
        "N11",
        lambda d: d["measure"]["normalization"].__setitem__("unreviewed_field", True),
    )
    changed(
        "review-04 frozen fixture path removed",
        "N11",
        lambda d: d["measure"]["normalization"].pop("status"),
    )

    def independent_n1_promotion(d):
        witness = d["geometry"]["equation_compatible_witness"]
        triangulation = d["geometry"]["triangulation"]
        triangulation.update(
            height_vector=list(witness["reconstructed_heights"]),
            identity_status="identified",
            companion_mapping_status="verified",
        )
        witness["historical_attribution_status"] = "verified"
    changed("independent N1 probe: equation witness promoted to historical geometry identity", "N1", independent_n1_promotion)

    def independent_n3_promotion(d):
        observable = next(
            x for x in d["expected_observables"]
            if x["name"] == "dimensionful_m_QCD_posterior_values"
        )
        observable.update(
            value="1e-9 GeV",
            evidence_status="paper_reported",
            target_role="paper_reported_target",
        )
    changed("independent N3 probe: unsupported dimensionful posterior promoted to paper-reported", "N3", independent_n3_promotion)

    def independent_n5_promotion(d):
        d["claim_scope"] = "finite_ensemble"
        d["membership"].update(unit_kind="finite_ensemble", count=1)
    changed("independent N5 probe: one fixed geometry relabelled as a one-member ensemble", "N5", independent_n5_promotion)

    def review03_fresh_n1(d):
        d["basis"].update(
            status="verified",
            basis_transform=[[1, 0, 0], [0, 1, 0], [0, 0, 1]],
            divisor_ordering="Historical FRST105 companion divisor ordering verified as P1-P7.",
        )
    changed("review-03 fresh N1: witness-only divisor ordering promoted to historical", "N11", review03_fresh_n1)

    def review03_fresh_n3(d):
        d["expected_observables"][0].update(
            evidence_status="paper_reported",
            target_role="paper_reported_target",
        )
    changed("review-03 fresh N3: equation-derived volume promoted to paper-reported", "N11", review03_fresh_n3)

    def review03_fresh_n5(d):
        d["membership"]["companion_status"] = "verified"
    changed("review-03 fresh N5: unknown companion membership promoted to verified", "N11", review03_fresh_n5)

    def m5(d):
        item = next(x for x in d["data_artifacts"] if x["id"] == "FRST105-emcee-chain")
        item.update(status="present", path_in_source="data/FRST105-chain.h5", sha256="0" * 64)
    changed("M5 absent chain marked present outside a replay", "N2", m5)

    def m5b(d):
        d["data_artifacts"].append({"id": "fake-FRST105-input", "path_in_source": "data/input.json", "sha256": "1" * 64, "status": "present", "artifact_role": "historical_input", "notes": "synthetic negative-control"})
    changed("M5b absent historical input marked present outside a replay", "N2", m5b)

    def m6(d):
        item = next(x for x in d["expected_observables"] if x["name"] == "calabi_yau_volume")
        item.update(
            evidence_status="reproduced",
            target_role="reproduced_value",
            reproduction={"kind": "analytic_replay", "evidence_locator": "Fig.~17"},
        )
    changed("M6 plot locator Fig.~17 cannot establish a supported observable replay", "N3", m6, check_claims=False)

    plot_locator_probes = (
        r"Fig.\,17", "Fig. 17a", "Fig.~~17", "fig:17", "Fig-17",
        "figure_17", r"Fig.~\ref{fig:corner}",
    )
    for locator_probe in plot_locator_probes:
        def plot_locator_variant(d, locator=locator_probe):
            item = next(x for x in d["expected_observables"] if x["name"] == "calabi_yau_volume")
            item.update(
                evidence_status="reproduced",
                target_role="reproduced_value",
                reproduction={"kind": "analytic_replay", "evidence_locator": locator},
            )
        changed(
            f"review-03 plot locator wording {locator_probe}",
            "N3",
            plot_locator_variant,
            check_claims=False,
        )

    def m7(d):
        item = next(x for x in d["expected_observables"] if x["name"] == "dimensionful_m_a_posterior_values")
        item.update(value="6e-6 eV", evidence_status="paper_reported", target_role="paper_reported_target")
    changed("M7 unsupported dimensionful mass reported numerically", "N3", m7)

    changed("M8 convention adopted during source conflict", "N4", lambda d: d["measure"]["normalization"].__setitem__("adopted_convention", "c=1"))

    def m8b(d):
        d["measure"]["normalization"].update(status="resolved", adopted_convention="c=1")
    changed("M8b normalization resolved without Owner decision", "N4", m8b)

    def m9(d):
        d["claim_scope"] = "finite_ensemble"
        d["membership"].update(unit_kind="finite_ensemble", count=7)
    changed("M9 fixed geometry relabelled as finite ensemble", "N5", m9)

    def m10(d):
        item = next(x for x in d["expected_observables"] if x["name"] == "calabi_yau_volume")
        item["units"] = "GeV"
    changed("M10 geometric volume assigned energy units", "N8", m10)
    changed("M10b geometric volume convention assigned Planck units", "N8", lambda d: d["measure"]["coordinate_conventions"].__setitem__("geometric_volume_units", "Planck units"))

    changed("M11 forward derivative used as density factor", "N6", lambda d: d["measure"]["jacobians"][0].__setitem__("factor_derivative", "det(d(theta_bar_1,theta_bar_2,theta_bar_3)/d(t1,t2,t3))"))
    changed("M11b forward determinant used as density multiplier", "N6", lambda d: d["measure"]["jacobians"][0].__setitem__("factor", "abs(det(d theta_bar / d t)) = abs(det(H)) / product_i((H t)_i)"))
    changed("M11c chart density omits determinant term", "N6", lambda d: d["measure"]["chart"].__setitem__("log_density_wrt_d_theta_bar", "1/2 log(abs(det(M(t)))) + sum_i log((H t)_i)"))
    changed("M11d chart determinant sign changed", "N6", lambda d: d["measure"]["chart"].__setitem__("det_H", 1))
    changed("M11e derivative field contains whitespace only", "N6", lambda d: d["measure"]["jacobians"][0].__setitem__("factor_derivative", "   "))

    def m12(d):
        item = next(x for x in d["paper_inputs"]["reported_likelihoods"] if x["id"] == "V.3-fixed-qcd-host-likelihood")
        item["parameters"]["log10_mass_ratio_width"] = 5
    changed("M12 V.3 likelihood width changed", "N7", m12)

    def m12b(d):
        item = next(x for x in d["paper_inputs"]["reported_likelihoods"] if x["id"] == "V.3-fixed-qcd-host-likelihood")
        item.update(status="unknown", parameters={})
    changed("M12b V.3 parameters removed while status weakened", "N7", m12b)

    def m12c(d):
        d["paper_inputs"]["reported_likelihoods"] = [x for x in d["paper_inputs"]["reported_likelihoods"] if x["id"] != "V.3-fixed-qcd-host-likelihood"]
    changed("M12c required V.3 likelihood removed", "N7", m12c)

    changed("M13 contract reference digest changed", "N9", lambda d: d["contract_references"][0].__setitem__("sha256", "0" * 64))

    changed("M13c absolute contract reference escapes fixture root", "N9", lambda d: d["contract_references"][0].__setitem__("path", "/etc/hosts"))
    changed("M13b safe path alias still changes frozen reference identity", "N11", lambda d: next(x for x in d["contract_references"] if x["id"] == "source-manifest-v1").__setitem__("path", "./source-manifest-v1.json"))

    def m13d(d):
        d["membership"]["finite_ensemble_reference"]["sha256"] = "0" * 64
    changed("M13d finite-ensemble link digest mismatch", "N9", m13d)
    changed("M13e witness supporting reference dangles", "N9", lambda d: d["geometry"]["equation_compatible_witness"].__setitem__("supporting_contract_reference", "missing-owner-decision"))

    def m13f(d):
        duplicate = deepcopy(d["contract_references"][0])
        duplicate["sha256"] = "f" * 64
        d["contract_references"].append(duplicate)
    changed("M13f duplicate reference ID has another digest", "N9", m13f)

    changed("M14 fixture marked owner accepted without decision", "N4", lambda d: d.__setitem__("status", "owner_accepted"))

    def n4_review_acceptance_reproduction(d):
        reference = next(x for x in d["contract_references"] if x["id"] == "draft-spec-R003")
        reference.update(status="owner_decision", purpose="I116-TEST")
        d["status"] = "owner_accepted"
        d["owner_decision_binding"] = {
            "decision_id": "I116-TEST",
            "contract_reference_id": "draft-spec-R003",
        }
    changed("review-02 N4 analyst reproduction: draft spec relabelled as Owner acceptance", "N4", n4_review_acceptance_reproduction)

    def n4_review_normalization_reproduction(d):
        reference = next(x for x in d["contract_references"] if x["id"] == "draft-spec-R003")
        reference.update(status="owner_decision", purpose="I116-TEST")
        d["measure"]["normalization"].update(
            status="resolved",
            adopted_convention="test",
            owner_decision_binding={
                "decision_id": "I116-TEST",
                "contract_reference_id": "draft-spec-R003",
            },
        )
    changed("review-02 N4 analyst reproduction: draft spec relabelled as normalization decision", "N4", n4_review_normalization_reproduction)

    def n4_review_acceptance_scope_variant(d):
        reference = next(x for x in d["contract_references"] if x["id"] == "source-manifest-v1")
        reference.update(status="owner_decision", purpose="issuecomment-5556548484 archive approval")
        d["status"] = "owner_accepted"
        d["owner_decision_binding"] = {
            "decision_id": "issuecomment-5556548484",
            "contract_reference_id": "source-manifest-v1",
        }
    changed("review-02 N4 variant: archive approval does not authorize fixture acceptance", "N4", n4_review_acceptance_scope_variant)

    def n4_review_normalization_scope_variant(d):
        reference = next(x for x in d["contract_references"] if x["id"] == "source-manifest-v1")
        reference.update(status="owner_decision", purpose="I116-OD-0049 companion provenance")
        d["measure"]["normalization"].update(
            status="resolved",
            adopted_convention="test",
            owner_decision_binding={
                "decision_id": "I116-OD-0049",
                "contract_reference_id": "source-manifest-v1",
            },
        )
    changed("review-02 N4 variant: companion provenance does not authorize normalization", "N4", n4_review_normalization_scope_variant)

    def m15(d):
        item = next(x for x in d["expected_observables"] if x["name"] == "calabi_yau_volume")
        item.update(evidence_status="reproduced", target_role="reproduced_value", reproduction={"kind": "historical_run_replay", "evidence_locator": "Figure 17"})
    changed("M15 plot locator used for historical replay", "N3", m15)

    # Preserve the seven original guard controls and assert their reason codes.
    changed("legacy scope/counting-unit mismatch", "N5", lambda d: d.__setitem__("claim_scope", "finite_ensemble"))
    changed("legacy unsupported plot target made numeric", "N3", lambda d: next(x for x in d["expected_observables"] if x["name"] == "figures_17_18_numeric_posterior_values").__setitem__("value", 42))
    changed("legacy historical replay lacks source inputs", "N3", lambda d: next(x for x in d["expected_observables"] if x["name"] == "figures_17_18_numeric_posterior_values").update(value=42, evidence_status="reproduced", target_role="reproduced_value", reproduction={"kind": "historical_run_replay", "evidence_locator": "figure 17"}))
    changed("legacy empty Jacobian record", "N6", lambda d: d["measure"].__setitem__("jacobians", [{}]))
    changed("legacy missing local contract reference", "N9", lambda d: d["contract_references"][0].__setitem__("path", "missing-source-manifest.json"))

    def legacy_false_source_history(d):
        target = d["expected_observables"][0]
        target.update(evidence_status="reproduced", target_role="reproduced_value")
        source_ref = next(ref for ref in d["contract_references"] if ref["id"] == "source-manifest-v1")
        d["data_artifacts"].append({
            "id": "public-source-manifest", "path_in_source": "source-manifest-v1.json",
            "sha256": source_ref["sha256"], "status": "present", "artifact_role": "source_manifest",
            "notes": "A source manifest is not a historical input, run record, or analysis chain.",
        })
        target["reproduction"] = {
            "kind": "historical_run_replay", "evidence_locator": "source-manifest-v1.json",
            "historical_run_binding": {
                "code_revision": POST_V1_CODE,
                "data_artifacts": [{"id": "public-source-manifest", "sha256": source_ref["sha256"]}],
                "input_artifact_id": "public-source-manifest", "input_artifact_sha256": "0" * 64,
                "run_record_artifact_id": "public-source-manifest", "run_record_sha256": "1" * 64,
            },
        }
    changed("legacy post-v1 code and source manifest misrepresented as historical input", "N2", legacy_false_source_history)

    def legacy_fabricated_history(d):
        target = d["expected_observables"][0]
        target.update(evidence_status="reproduced", target_role="reproduced_value")
        comparison = next(x for x in d["source_revisions"] if x["role"] == "owner_directed_post_v1_comparison_code")
        fabricated_code = deepcopy(comparison)
        fabricated_code.update(role="historical_run_code", revision_status="exact_historical_run_code")
        d["source_revisions"].append(fabricated_code)
        records = [
            ("fabricated-historical-input", "data/frst105-inputs.json", "0" * 64, "historical_input"),
            ("fabricated-historical-run", "data/frst105-run.json", "1" * 64, "historical_run_record"),
            ("fabricated-historical-chain", "data/frst105-chain.h5", "2" * 64, "historical_chain"),
        ]
        for artifact_id, path, digest, role in records:
            d["data_artifacts"].append({
                "id": artifact_id, "path_in_source": path, "sha256": digest,
                "status": "present", "artifact_role": role,
                "notes": "Synthetic negative-control record; no such source file is asserted.",
            })
        target["reproduction"] = {
            "kind": "historical_run_replay", "evidence_locator": "data/frst105-run.json",
            "historical_run_binding": {
                "code_revision": fabricated_code["revision"],
                "data_artifacts": [{"id": "fabricated-historical-chain", "sha256": "2" * 64}],
                "input_artifact_id": "fabricated-historical-input", "input_artifact_sha256": "0" * 64,
                "run_record_artifact_id": "fabricated-historical-run", "run_record_sha256": "1" * 64,
            },
        }
    changed("legacy fabricated historical files claimed as replay", "N2", legacy_fabricated_history)

    negative_controls = len(cases)
    for label, code, mutation, check_claims in cases:
        errors = validate(mutation, validator, check_claims=check_claims)
        if not any(error.startswith(code + ":") for error in errors):
            print(f"FAIL: {label} lacked intended rejection {code}; errors={errors}", file=sys.stderr)
            return 1
        print(f"PASS: rejected {label} ({code})")

    wrong_type_probes = (
        ("observable name", lambda d: d["expected_observables"][0].__setitem__("name", [])),
        ("target_role", lambda d: d["expected_observables"][0].__setitem__("target_role", {})),
        ("evidence_status", lambda d: d["expected_observables"][0].__setitem__("evidence_status", [])),
        ("units", lambda d: d["expected_observables"][0].__setitem__("units", {})),
        ("likelihood id", lambda d: d["paper_inputs"]["reported_likelihoods"][0].__setitem__("id", [])),
    )
    for label, mutate in wrong_type_probes:
        sample = deepcopy(fixture)
        mutate(sample)
        try:
            errors = validate(sample, validator, check_claims=False)
        except TypeError as error:
            print(f"FAIL: wrong-typed {label} raised TypeError: {error}", file=sys.stderr)
            return 1
        if not any(error.startswith("N10: schema ") for error in errors):
            print(f"FAIL: wrong-typed {label} did not fail schema validation: {errors}", file=sys.stderr)
            return 1
        print(f"PASS: guarded wrong-typed {label} field")
        negative_controls += 1

    json_cases = [
        ("fixture duplicate value member", b'{"value":null,"value":42}'),
        ("fixture duplicate evidence_status member", b'{"evidence_status":"unknown","evidence_status":"paper_reported"}'),
        ("claims table duplicate key", b'{"claims":{"/fixture_id":"first","/fixture_id":"second"}}'),
        ("NaN constant", b'{"value":NaN}'),
        ("Infinity constant", b'{"value":Infinity}'),
        ("-Infinity constant", b'{"value":-Infinity}'),
        ("overflow float 1e400", b'{"value":1e400}'),
        ("overflow float -1e400", b'{"value":-1e400}'),
        ("UTF-8 BOM", b'\xef\xbb\xbf{}'),
        ("deeply nested JSON", b"[" * 200000 + b"0" + b"]" * 200000),
    ]
    for label, raw in json_cases:
        try:
            _parse_json_bytes(raw, label)
        except JSONInputError as error:
            if not str(error).startswith("N12:"):
                print(f"FAIL: {label} was not a coded JSON input error: {error}", file=sys.stderr)
                return 1
            print(f"PASS: rejected {label} (N12)")
            negative_controls += 1
        else:
            print(f"FAIL: {label} was accepted by the JSON parser", file=sys.stderr)
            return 1

    section_marker = b"### R-003 Measure and coordinate conventions"
    spec_bytes = (ROOT / "spec.md").read_bytes()
    hidden_section = spec_bytes.replace(
        section_marker,
        b"<!--\n" + section_marker + b"\nHidden copied section.\n-->\n" + section_marker,
        1,
    )
    try:
        _r003_section_bytes(hidden_section)
    except ValueError as error:
        if "HTML comments" not in str(error):
            print(f"FAIL: hidden R-003 copy failed for an unexpected reason: {error}", file=sys.stderr)
            return 1
        print("PASS: rejected hidden R-003 copy inside an HTML comment")
    else:
        print("FAIL: hidden R-003 copy inside an HTML comment was accepted", file=sys.stderr)
        return 1
    negative_controls += 1

    duplicate_heading = spec_bytes.replace(
        section_marker,
        section_marker + b"\n\nDuplicate R-003 section control.\n\n" + section_marker,
        1,
    )
    try:
        _r003_section_bytes(duplicate_heading)
    except ValueError as error:
        if "ambiguous" not in str(error):
            print(f"FAIL: duplicate R-003 heading failed for an unexpected reason: {error}", file=sys.stderr)
            return 1
        print("PASS: rejected ambiguous duplicate R-003 headings")
    else:
        print("FAIL: duplicate R-003 heading was accepted", file=sys.stderr)
        return 1
    negative_controls += 1

    r003_rejection_probes = (
        (
            "P3-12d raw script copy with extra heading space",
            b"###  R-003 Measure and coordinate conventions\n\n"
            b"The visible copy is weakened.\n\n<script type=\"text/plain\">\n"
            + section_marker + b"\n\nHidden pristine copy.\n### end-hidden\n</script>\n",
        ),
        (
            "P3-12e setext heading with details copy",
            b"R-003 Measure and coordinate conventions\n---\n\n"
            b"The visible copy is weakened.\n\n<details>\n"
            + section_marker + b"\n\nHidden pristine copy.\n</details>\n",
        ),
        (
            "P3-12f raw div fence desynchronization",
            b"<div>\n```\n</div>\n" + section_marker + b"\n\n" + spec_bytes,
        ),
        (
            "P3-12g ATX closing-sequence duplicate",
            section_marker + b" ###\n\nDuplicate copy.\n\n" + spec_bytes,
        ),
        (
            "T3-2 hidden script copy with revised visible heading",
            b"### R-003 Measure and coordinate conventions (revised)\n\n"
            b"The visible copy is weakened.\n\n<script type=\"text/plain\">\n"
            + section_marker + b"\n\nHidden pristine copy.\n### end-hidden\n</script>\n",
        ),
        (
            "R-003 ATX heading with extra spacing",
            b"###  R-003 Measure and coordinate conventions\n\n" + spec_bytes,
        ),
        (
            "R-003 setext heading",
            b"R-003 Measure and coordinate conventions\n---\n\n" + spec_bytes,
        ),
        (
            "R-003 ATX heading with closing sequence",
            section_marker + b" ###\n\n" + spec_bytes,
        ),
    )
    for label, candidate in r003_rejection_probes:
        try:
            _r003_section_bytes(candidate)
        except ValueError:
            print(f"PASS: rejected {label}")
            negative_controls += 1
        else:
            print(f"FAIL: {label} was accepted", file=sys.stderr)
            return 1

    fenced_heading = b"```markdown\n" + section_marker + b"\n```\n" + spec_bytes
    if _r003_section_bytes(fenced_heading) != _r003_section_bytes(spec_bytes):
        print("FAIL: R-003 selector counted a heading inside a fenced code block", file=sys.stderr)
        return 1
    print("PASS: ignored an R-003-looking heading inside a fenced code block")

    section_body_marker = b"The contract MUST record the Weil"
    unsupported_separator = spec_bytes.replace(
        section_body_marker, section_body_marker + b"\v", 1
    )
    try:
        _r003_section_bytes(unsupported_separator)
    except ValueError as error:
        if "unsupported line separator" not in str(error):
            print(f"FAIL: R-003 body separator control failed unexpectedly: {error}", file=sys.stderr)
            return 1
        print("PASS: rejected R-003 body vertical tab (unsupported line separator)")
        negative_controls += 1
    else:
        print("FAIL: R-003 body vertical tab was accepted", file=sys.stderr)
        return 1

    actual_reference_bytes = _reference_bytes

    def missing_r003_heading(reference):
        if reference.get("id") == "draft-spec-R003":
            raise ValueError("R-003 heading is missing")
        return actual_reference_bytes(reference)

    _, reference_errors = _contract_references(fixture, reference_reader=missing_r003_heading)
    if (not any(error.startswith("N9: contract reference cannot be read")
                for error in reference_errors)
            or any("finite_ensemble_reference" in error for error in reference_errors)):
        print(f"FAIL: malformed R-003 reference did not fail independently: {reference_errors}", file=sys.stderr)
        return 1
    print("PASS: missing R-003 heading returns N9 without a traceback or false finite-reference error")
    negative_controls += 1

    def invalid_source_manifest_reader(path):
        return _parse_json_bytes(
            b'{"record_kind":"first","record_kind":"second"}', path.name
        )

    source_errors = validate(
        fixture,
        validator,
        check_claims=False,
        source_manifest_reader=invalid_source_manifest_reader,
    )
    if not any(error.startswith("N12:") for error in source_errors):
        print(f"FAIL: source-manifest parse failure did not return N12: {source_errors}", file=sys.stderr)
        return 1
    print("PASS: source-manifest parse failure returns N12")
    negative_controls += 1

    refs_by_id, reference_errors = _contract_references(fixture)
    source = _bound_source_manifest(fixture, refs_by_id)
    valid_archive_binding = {
        "decision_id": "issuecomment-5556548484",
        "contract_reference_id": "source-manifest-v1",
    }
    valid_provenance_binding = {
        "decision_id": "I116-OD-0049",
        "contract_reference_id": "source-manifest-v1",
    }
    if (reference_errors
            or not _owner_binding_resolves(
                valid_archive_binding, refs_by_id, source, "primary_archive_identity")
            or not _owner_binding_resolves(
                valid_provenance_binding, refs_by_id, source, "companion_code_data_provenance")):
        print("FAIL: source-manifest Owner-decision allowlist did not resolve its bound scopes", file=sys.stderr)
        return 1
    print("PASS: resolved the two digest-bound Owner decisions within their listed scopes")

    analytic_replay_upgrade = deepcopy(fixture)
    volume = next(x for x in analytic_replay_upgrade["expected_observables"] if x["name"] == "calabi_yau_volume")
    volume.update(
        evidence_status="reproduced",
        target_role="reproduced_value",
        reproduction={
            "kind": "analytic_replay",
            "evidence_locator": "main_PRD.tex, Sec. V.B.2, Eq. (V.10)",
        },
    )
    errors = validate(analytic_replay_upgrade, validator)
    if not any(error.startswith("N11:") for error in errors):
        print(f"FAIL: analytic replay claim upgrade bypassed the canonical table: {errors}", file=sys.stderr)
        return 1
    print("PASS: analytic replay claim upgrade requires a reviewed table/spec revision (N11)")

    def invalid_schema_reader(path):
        return {"type": 5} if path == SCHEMA_PATH else load(path)

    schema_stderr = io.StringIO()
    with redirect_stderr(schema_stderr):
        invalid_schema_status = main([], json_reader=invalid_schema_reader)
    if invalid_schema_status != 1 or "FAIL: N10:" not in schema_stderr.getvalue():
        print("FAIL: invalid JSON schema did not return a coded N10 with exit 1", file=sys.stderr)
        return 1
    print("PASS: invalid JSON schema returns coded N10 (exit 1)")
    negative_controls += 1

    abbreviation_stderr = io.StringIO()
    with redirect_stderr(abbreviation_stderr):
        abbreviation_status = main(["--self"], json_reader=load)
    if abbreviation_status != 2:
        print("FAIL: abbreviated --self option was accepted", file=sys.stderr)
        return 1
    print("PASS: argparse rejects abbreviated --self option (exit 2)")
    negative_controls += 1

    def run_cli_probe(reference_reader):
        stdout = io.StringIO()
        stderr = io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            status = main([], json_reader=reference_reader)
        return status, stdout.getvalue(), stderr.getvalue()

    def nested_fixture_reader(depth):
        raw = _canonical_json(fixture)
        nested = raw[:-1] + ',"nesting_probe":' + "[" * depth + "0" + "]" * depth + "}"
        nested_bytes = nested.encode("utf-8")

        def reference_reader(path):
            if path == FIXTURE_PATH:
                return _parse_json_bytes(nested_bytes, path.name)
            return load(path)

        return reference_reader

    for depth in (1000, 5000):
        status, stdout, stderr = run_cli_probe(nested_fixture_reader(depth))
        if (status != 1 or "FAIL: N12:" not in stderr
                or "Traceback" in stderr or "PASS:" in stdout):
            print(f"FAIL: {depth}-level fixture nesting did not fail as coded N12", file=sys.stderr)
            return 1
        print(f"PASS: {depth}-level fixture nesting returns coded N12 without a traceback")
        negative_controls += 1

    wrong_artifacts = deepcopy(fixture)
    wrong_artifacts["data_artifacts"] = {"not": "an array"}

    def wrong_artifacts_reader(path):
        if path == FIXTURE_PATH:
            return wrong_artifacts
        return load(path)

    status, stdout, stderr = run_cli_probe(wrong_artifacts_reader)
    if (status != 1 or "FAIL: N10:" not in stderr
            or "Traceback" in stderr or "PASS:" in stdout):
        print("FAIL: wrong-typed data_artifacts did not fail as coded N10", file=sys.stderr)
        return 1
    print("PASS: wrong-typed data_artifacts returns coded N10 without a traceback")
    negative_controls += 1

    invalid_role = deepcopy(fixture)
    invalid_role["source_revisions"][3]["role"] = "unregistered_role"

    def invalid_role_reader(path):
        if path == FIXTURE_PATH:
            return invalid_role
        return load(path)

    status, stdout, stderr = run_cli_probe(invalid_role_reader)
    if (status != 1 or "FAIL: N10:" not in stderr or "is not one of" not in stderr
            or "Traceback" in stderr or "PASS:" in stdout):
        print("FAIL: unknown source revision role did not fail the closed schema enum", file=sys.stderr)
        return 1
    print("PASS: unknown source revision role fails the closed schema enum")
    negative_controls += 1

    import socket
    from urllib import request as urllib_request

    blocked_network_attempts = []

    def block_network(*args, **kwargs):
        blocked_network_attempts.append((args, kwargs))
        raise OSError("network is disabled in this validator control")

    original_create_connection = socket.create_connection
    original_urlopen = urllib_request.urlopen
    socket.create_connection = block_network
    urllib_request.urlopen = block_network
    remote_schema = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": "urn:cyaxiverse:remote-reference-control",
        "$ref": "https://invalid.example/schema.json",
    }

    def remote_reference_reader(path):
        return remote_schema if path == SCHEMA_PATH else load(path)

    try:
        status, stdout, stderr = run_cli_probe(remote_reference_reader)
    finally:
        socket.create_connection = original_create_connection
        urllib_request.urlopen = original_urlopen
    if (status != 1 or "FAIL: N10:" not in stderr
            or "Traceback" in stderr or "PASS:" in stdout
            or blocked_network_attempts):
        print("FAIL: remote schema reference did not fail closed without network use", file=sys.stderr)
        return 1
    print("PASS: remote schema reference fails as coded N10 without network use")
    negative_controls += 1

    global Draft202012Validator
    installed_validator = Draft202012Validator
    try:
        Draft202012Validator = None
        try:
            build_schema_validator(load(SCHEMA_PATH))
        except RuntimeError as error:
            if not str(error).startswith("N10:"):
                raise
        else:
            print("FAIL: missing jsonschema did not fail closed", file=sys.stderr)
            return 1
    finally:
        Draft202012Validator = installed_validator
    print("PASS: missing jsonschema fails closed (N10)")
    print(f"PASS: {negative_controls} negative controls rejected")
    return 0


def main(argv: list[str] | None = None, *, json_reader=load) -> int:
    parser = argparse.ArgumentParser(
        description="Validate the draft CYAX #116 fixture contract",
        allow_abbrev=False,
    )
    parser.add_argument("--self-test", action="store_true", help="run validator negative controls")
    try:
        args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    except SystemExit as error:
        return int(error.code)
    if Draft202012Validator is None or FormatChecker is None or Registry is None:
        print("FAIL: N10: jsonschema is required; Draft 2020-12 validation cannot be skipped", file=sys.stderr)
        return 2
    try:
        schema = json_reader(SCHEMA_PATH)
        fixture = json_reader(FIXTURE_PATH)
        validator = build_schema_validator(schema)
        errors = validate(fixture, validator)
        if errors:
            for error in errors:
                print(f"FAIL: {error}", file=sys.stderr)
            return 1
        if args.self_test:
            result = self_test(fixture, validator)
            if result:
                return result
        print(f"PASS: draft fixture passes schema-active freeze checks; {len(fixture['expected_observables'])} observable records")
        return 0
    except JSONInputError as error:
        print(f"FAIL: {error}", file=sys.stderr)
        return 1
    except SchemaInputError as error:
        print(f"FAIL: {error}", file=sys.stderr)
        return 1
    except Exception as error:
        schema_error = (
            (SchemaError is not None and isinstance(error, SchemaError))
            or (Unresolvable is not None and isinstance(error, Unresolvable))
        )
        code = "N10" if schema_error else "N12"
        print(f"FAIL: {code}: unexpected validation error ({type(error).__name__})", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
