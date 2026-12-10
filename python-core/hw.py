"""Offline hardware queries; neither profile data nor placement grants legality.

Profile v1 has optional [links.<profile_key>],
[collectives.<transport>.<op>], and [kernels.<device_profile>.<op>] tables.
Link and collective entries use latency_us and bandwidth_gb_per_s (decimal
GB/s). Collective bandwidth is effective payload bandwidth for the given op.
Kernel entries use latency_us and us_per_limb_at_log_n_16; estimates scale
linearly with limbs and polynomial length. Missing estimates are +inf.

Placement v1 has optional [placements.<value>] overrides: either a device,
or a domain, kind (shard/replica/partial), axis (limb/digit/batch), and rank_map.
The map follows the domain's rank order; a rank may have no indices. Validation
against a particular IR value's active index set is left to the compiler.
"""

import ctypes as ct
from dataclasses import dataclass
from functools import cache
from hashlib import sha256
import json
import math
from pathlib import Path
import struct
import tomllib
from weakref import finalize


_LINK_TRANSPORTS = {"nvlink", "pcie", "host_staged"}
_DOMAIN_TRANSPORTS = {"nccl", "nvlink", "p2p", "pcie", "host_staged"}
_U32_MAX = (1 << 32) - 1
_U64_MAX = (1 << 64) - 1


@dataclass(frozen=True, slots=True)
class DeviceLimits:
    memory_bytes: int
    compute_units: int
    queues: int
    shared_mem_per_block: int | None = None


@dataclass(frozen=True, slots=True)
class Device:
    id: str
    backend: str
    exec_targets: tuple[str, ...]
    node_id: int
    profile: str
    limits: DeviceLimits


@dataclass(frozen=True, slots=True)
class LinkLegality:
    src: str
    dst: str
    transport: str
    peer_access: bool
    profile_key: str


@dataclass(frozen=True, slots=True)
class _Domain:
    id: str
    ordered_members: tuple[str, ...]
    transport: str


@dataclass(frozen=True, slots=True)
class _Costs:
    links: tuple[tuple[str, float, float], ...] = ()
    collectives: tuple[tuple[str, str, float, float], ...] = ()
    kernels: tuple[tuple[str, str, float, float], ...] = ()


def _table(value, path, required=(), optional=()):
    if not isinstance(value, dict):
        raise ValueError(f"{path}: expected a table")
    missing = set(required) - value.keys()
    unknown = value.keys() - set(required) - set(optional)
    if missing:
        raise ValueError(f"{path}: missing fields {', '.join(sorted(missing))}")
    if unknown:
        raise ValueError(f"{path}: unknown fields {', '.join(sorted(unknown))}")


def _array(value, path, *, nonempty=False):
    if not isinstance(value, list) or (nonempty and not value):
        raise ValueError(f"{path}: expected {'a nonempty' if nonempty else 'an'} array")
    return value


def _string(value, path, choices=None):
    if not isinstance(value, str) or not value or value.strip() != value:
        raise ValueError(f"{path}: expected a nonempty string without surrounding whitespace")
    if choices is not None and value not in choices:
        raise ValueError(f"{path}: expected one of {', '.join(sorted(choices))}")
    return value


def _uint(value, path, *, minimum=0, maximum=_U32_MAX):
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"{path}: expected an integer in [{minimum}, {maximum}]")
    return value


def _bool(value, path):
    if type(value) is not bool:
        raise ValueError(f"{path}: expected a boolean")


def _number(value, path, *, positive):
    # TOML integers fit in 64 bits, but tomllib accepts arbitrary Python ints.
    if type(value) is int and not -_U64_MAX <= value <= _U64_MAX:
        raise ValueError(f"{path}: integer out of range")
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{path}: expected a finite number")
    if value < 0 or (positive and value == 0):
        raise ValueError(f"{path}: expected {'a positive' if positive else 'a nonnegative'} number")
    return float(value) if value else 0.0


def _unique(value, seen, path):
    if value in seen:
        raise ValueError(f"{path}: duplicate {value!r}")
    seen.add(value)


def _strings(value, path):
    seen = set()
    for i, item in enumerate(_array(value, path, nonempty=True)):
        field = f"{path}[{i}]"
        _unique(_string(item, field), seen, field)
    return tuple(value)


def _reference(value, available, path):
    if _string(value, path) not in available:
        raise ValueError(f"{path}: unknown ID {value!r}")
    return value


def _load(path, required=(), optional=()):
    with Path(path).open("rb") as file:
        data = tomllib.load(file)
    _table(data, str(path), ("schema_version", *required), optional)
    _uint(data["schema_version"], f"{path}: schema_version", minimum=1, maximum=1)
    return data


def _target(path):
    data = _load(path, ("name", "devices"), ("spmd_multi_node", "links", "collective_domains"))
    _string(data["name"], "name")
    _bool(data.setdefault("spmd_multi_node", False), "spmd_multi_node")
    devices, links, domains = [], [], []
    device_ids, link_pairs, domain_ids = set(), set(), set()

    for i, dev in enumerate(_array(data["devices"], "devices", nonempty=True)):
        loc = f"devices[{i}]"
        _table(dev, loc, ("id", "backend", "exec_targets", "node_id", "profile", "limits"))
        _unique(_string(dev["id"], f"{loc}.id"), device_ids, f"{loc}.id")
        _string(dev["backend"], f"{loc}.backend", {"cpu", "cuda"})
        targets = _strings(dev["exec_targets"], f"{loc}.exec_targets")
        _uint(dev["node_id"], f"{loc}.node_id")
        _string(dev["profile"], f"{loc}.profile")
        limits = dev["limits"]
        required = ("memory_bytes", "compute_units", "queues")
        shared = ("shared_mem_per_block",)
        if dev["backend"] == "cuda":
            _table(limits, f"{loc}.limits", required + shared)
        else:
            _table(limits, f"{loc}.limits", required, shared)
        for key, value in limits.items():
            _uint(value, f"{loc}.limits.{key}", minimum=1,
                  maximum=_U64_MAX if key == "memory_bytes" else _U32_MAX)
        devices.append(Device(dev["id"], dev["backend"], targets, dev["node_id"],
                              dev["profile"], DeviceLimits(**limits)))

    for i, link in enumerate(_array(data.setdefault("links", []), "links")):
        loc = f"links[{i}]"
        _table(link, loc, ("src", "dst", "transport", "peer_access", "profile_key"))
        src = _reference(link["src"], device_ids, f"{loc}.src")
        dst = _reference(link["dst"], device_ids, f"{loc}.dst")
        if src == dst:
            raise ValueError(f"{loc}: link endpoints must be distinct")
        _unique((src, dst), link_pairs, loc)
        _string(link["transport"], f"{loc}.transport", _LINK_TRANSPORTS)
        _bool(link["peer_access"], f"{loc}.peer_access")
        if link["transport"] == "host_staged" and link["peer_access"]:
            raise ValueError(f"{loc}: host_staged links cannot have peer_access")
        _string(link["profile_key"], f"{loc}.profile_key")
        links.append(LinkLegality(**link))

    for i, domain in enumerate(_array(data.setdefault("collective_domains", []), "collective_domains")):
        loc = f"collective_domains[{i}]"
        _table(domain, loc, ("id", "ordered_members", "transport"))
        _unique(_string(domain["id"], f"{loc}.id"), domain_ids, f"{loc}.id")
        members = _strings(domain["ordered_members"], f"{loc}.ordered_members")
        for member in members:
            _reference(member, device_ids, f"{loc}.ordered_members")
        _string(domain["transport"], f"{loc}.transport", _DOMAIN_TRANSPORTS)
        domains.append(_Domain(domain["id"], members, domain["transport"]))
    return data, tuple(devices), tuple(links), tuple(domains)


def _profile(path):
    if path is None:
        return None, _Costs()
    data = _load(path, optional=("name", "links", "collectives", "kernels"))
    if "name" in data:
        _string(data["name"], "name")

    def entries(section, rate_key, *, nested):
        table = data.setdefault(section, {})
        if not isinstance(table, dict):
            raise ValueError(f"{section}: expected a table")

        def cost(entry, loc):
            _table(entry, loc, ("latency_us", rate_key))
            entry["latency_us"] = _number(entry["latency_us"], f"{loc}.latency_us", positive=False)
            entry[rate_key] = _number(entry[rate_key], f"{loc}.{rate_key}", positive=True)
            return entry["latency_us"], entry[rate_key]

        for key, entry in table.items():
            loc = f"{section}.{key}"
            _string(key, loc, _DOMAIN_TRANSPORTS if section == "collectives" else None)
            if not nested:
                yield key, *cost(entry, loc)
                continue
            if not isinstance(entry, dict):
                raise ValueError(f"{loc}: expected a table of operation costs")
            for op, values in entry.items():
                _string(op, f"{loc}.{op}")
                yield key, op, *cost(values, f"{loc}.{op}")

    return data, _Costs(
        tuple(entries("links", "bandwidth_gb_per_s", nested=False)),
        tuple(entries("collectives", "bandwidth_gb_per_s", nested=True)),
        tuple(entries("kernels", "us_per_limb_at_log_n_16", nested=True)),
    )


def _placement(path, devices, domains):
    if path is None:
        return None
    data = _load(path, optional=("placements",))
    placements = data.setdefault("placements", {})
    if not isinstance(placements, dict):
        raise ValueError("placements: expected a table")
    device_ids = {dev.id for dev in devices}
    domain_sizes = {domain.id: len(domain.ordered_members) for domain in domains}
    for name, entry in placements.items():
        loc = f"placements.{name}"
        _string(name, loc)
        if isinstance(entry, dict) and "device" in entry:
            _table(entry, loc, ("device",))
            _reference(entry["device"], device_ids, f"{loc}.device")
            continue
        _table(entry, loc, ("domain", "kind", "axis", "rank_map"))
        domain = _reference(entry["domain"], domain_sizes, f"{loc}.domain")
        kind = _string(entry["kind"], f"{loc}.kind", {"shard", "replica", "partial"})
        _string(entry["axis"], f"{loc}.axis", {"limb", "digit", "batch"})
        ranks = _array(entry["rank_map"], f"{loc}.rank_map")
        if len(ranks) != domain_sizes[domain]:
            raise ValueError(f"{loc}.rank_map: expected one array per rank in {domain!r}")
        shard_ids = set()
        for i, rank in enumerate(ranks):
            field = f"{loc}.rank_map[{i}]"
            seen = shard_ids if kind == "shard" else set()
            for index in _array(rank, field):
                if isinstance(index, str) and entry["axis"] == "limb":
                    _string(index, field)
                else:
                    _uint(index, field, maximum=_U64_MAX)
                _unique(index, seen, field)
    return data


@dataclass(frozen=True, slots=True)
class HwQuery:
    """Read-only snapshot of a validated target, profile and placement."""

    _devices: tuple[Device, ...]
    _links: tuple[LinkLegality, ...]
    _domains: tuple[_Domain, ...]
    _costs: _Costs
    _canonical_json: str
    fingerprint: str

    @property
    def normalized(self) -> dict:
        """Return an independent normalized dictionary (target/profile/placement)."""
        return json.loads(self._canonical_json)

    def to_snapshot_json(self) -> str:
        """Serialize just the validated query state, not the TOML or its fingerprint.

        The v1 wire layout is documented in HwQuerySnapshot.h. Array rows
        avoid duplicate-object-key ambiguity. Device/target/rank order is
        significant; cost-table order is not. Costs are exact binary64 bits.
        """
        def bits(value):
            return int.from_bytes(struct.pack(">d", value), "big")

        def costs(rows):
            return [[*key, bits(latency), bits(rate)] for *key, latency, rate in sorted(rows)]

        devices = [[d.id, d.backend, d.exec_targets, d.node_id, d.profile,
                    [d.limits.memory_bytes, d.limits.compute_units, d.limits.queues,
                     d.limits.shared_mem_per_block]] for d in self._devices]
        links = [[link.src, link.dst, link.transport, link.peer_access, link.profile_key]
                 for link in self._links]
        domains = [[d.id, d.ordered_members, d.transport] for d in self._domains]
        return json.dumps([1, devices, links, domains, costs(self._costs.links),
                           costs(self._costs.collectives), costs(self._costs.kernels)],
                          separators=(",", ":"), allow_nan=False)

    def to_native(self) -> "NativeHwQuery":
        """Make an independent, read-only C++ snapshot without reopening any files."""
        return NativeHwQuery(self.to_snapshot_json())

    # Hard legality: consult only the target, never the cost data.
    def devices(self) -> tuple[Device, ...]:
        return self._devices

    def supports_exec_target(self, dev: str, exec_target: str) -> bool:
        return any(d.id == dev and exec_target in d.exec_targets for d in self._devices)

    def device_limits(self, dev: str) -> DeviceLimits:
        for device in self._devices:
            if device.id == dev:
                return device.limits
        raise KeyError(dev)

    def query_link(self, src_dev: str, dst_dev: str) -> LinkLegality | None:
        return next((link for link in self._links if (link.src, link.dst) == (src_dev, dst_dev)), None)

    def has_collective_domain(self, domain_id: str) -> bool:
        return any(domain.id == domain_id for domain in self._domains)

    def domain_members(self, domain_id: str) -> tuple[str, ...]:
        return next((d.ordered_members for d in self._domains if d.id == domain_id), ())

    # Soft costs: missing routes or calibrations return infinity, not legality.
    def estimate_move_us(self, src_dev: str, dst_dev: str, bytes: int) -> float:
        _uint(bytes, "bytes", maximum=_U64_MAX)
        if src_dev == dst_dev and any(d.id == src_dev for d in self._devices):
            return 0.0
        link = self.query_link(src_dev, dst_dev)
        if link is not None:
            for key, latency, bandwidth in self._costs.links:
                if key == link.profile_key:
                    return latency + (bytes / 1000) / bandwidth
        return math.inf

    def estimate_collective_us(self, domain_id: str, op: str, bytes: int) -> float:
        _uint(bytes, "bytes", maximum=_U64_MAX)
        for domain in self._domains:
            if domain.id == domain_id:
                for transport, operation, latency, bandwidth in self._costs.collectives:
                    if (transport, operation) == (domain.transport, op):
                        return latency + (bytes / 1000) / bandwidth
                break
        return math.inf

    def estimate_kernel_us(self, dev: str, op: str, limbs: int, logN: int) -> float:
        _uint(limbs, "limbs")
        _uint(logN, "logN")
        for device in self._devices:
            if device.id == dev:
                for profile, operation, latency, unit_time in self._costs.kernels:
                    if (profile, operation) == (device.profile, op):
                        if not limbs:
                            return latency
                        try:
                            return latency + math.ldexp(unit_time, logN - 16) * limbs
                        except OverflowError:
                            return math.inf
                break
        return math.inf


class _HwString(ct.Structure):
    _fields_ = (("data", ct.c_char_p), ("size", ct.c_size_t))

    @classmethod
    def from_bytes(cls, data: bytes):
        return cls(data, len(data))


@cache
def _native_api():
    # Loading hw.py and using load_query() remain independent of MLIR. Resolve
    # the common CAPI *next to the selected registration adapter*: a wheel can
    # contain only the versioned soname, while a build tree also has symlinks.
    from ._native.loader import load_native

    root = Path(load_native().__file__).parent
    files = {p.resolve() for pattern in ("libHefraPythonCAPI.so*", "libHefraPythonCAPI*.dylib",
                                         "HefraPythonCAPI.dll") for p in root.glob(pattern) if p.is_file()}
    if len(files) != 1:
        raise RuntimeError(f"expected one HefraPythonCAPI library in {root}, found {len(files)}")
    lib = ct.CDLL(str(files.pop()))
    ptr, handle, s = ct.POINTER, ct.c_void_p, _HwString

    def bind(name, result, *args):
        fn = getattr(lib, "hefra_hw_query_" + name)
        fn.restype, fn.argtypes = result, args

    bind("create_from_json", ct.c_char_p, s, ptr(handle))
    bind("destroy", None, handle)
    bind("free_string", None, ct.c_void_p)
    for name, args, out in (
        ("devices", (), ct.c_void_p), ("device_limits", (s,), ct.c_void_p),
        ("query_link", (s, s), ct.c_void_p), ("domain_members", (s,), ct.c_void_p),
        ("supports_exec_target", (s, s), ct.c_int), ("has_collective_domain", (s,), ct.c_int),
        ("estimate_move_us", (s, s, ct.c_uint64), ct.c_double),
        ("estimate_collective_us", (s, s, ct.c_uint64), ct.c_double),
        ("estimate_kernel_us", (s, s, ct.c_uint32, ct.c_uint32), ct.c_double),
    ):
        bind(name, ct.c_char_p, handle, *args, ptr(out))
    return lib


@dataclass(frozen=True, slots=True, init=False, eq=False, repr=False)
class NativeHwQuery:
    """Read-only compiler snapshot; all query methods execute in HefraPythonCAPI."""

    _lib: ct.CDLL
    _handle: ct.c_void_p

    def __init__(self, snapshot_json: str | bytes):
        data = snapshot_json.encode("utf-8") if isinstance(snapshot_json, str) else snapshot_json
        if not isinstance(data, bytes):
            raise TypeError("expected snapshot JSON text or bytes")
        lib = _native_api()
        handle = ct.c_void_p()
        error = lib.hefra_hw_query_create_from_json(_HwString.from_bytes(data), ct.byref(handle))
        if error is not None:
            raise ValueError(error.decode("utf-8", errors="replace"))
        # Tie ownership to the handle, not the wrapper (including shallow copies).
        finalize(handle, lib.hefra_hw_query_destroy, handle.value)
        object.__setattr__(self, "_lib", lib)
        object.__setattr__(self, "_handle", handle)

    def _query(self, name, *args):
        fn = getattr(self._lib, "hefra_hw_query_" + name)
        # The final parameter is an output pointer of the registered type.
        out = fn.argtypes[-1]._type_()
        inputs = [_HwString.from_bytes(x.encode("utf-8")) if isinstance(x, str) else x for x in args]
        error = fn(self._handle, *inputs, ct.byref(out))
        if error is not None:
            if name == "device_limits" and error == b"unknown device":
                raise KeyError(args[0])
            raise RuntimeError(error.decode("utf-8", errors="replace"))
        if isinstance(out, ct.c_void_p):
            try:
                return json.loads(ct.string_at(out))
            finally:
                self._lib.hefra_hw_query_free_string(out)
        return out.value

    def devices(self) -> tuple[Device, ...]:
        return tuple(Device(d["id"], d["backend"], tuple(d["exec_targets"]), d["node_id"],
                            d["profile"], DeviceLimits(**d["limits"])) for d in self._query("devices"))

    def supports_exec_target(self, dev: str, exec_target: str) -> bool:
        return bool(self._query("supports_exec_target", dev, exec_target))

    def device_limits(self, dev: str) -> DeviceLimits:
        return DeviceLimits(**self._query("device_limits", dev))

    def query_link(self, src_dev: str, dst_dev: str) -> LinkLegality | None:
        link = self._query("query_link", src_dev, dst_dev)
        return LinkLegality(**link) if link is not None else None

    def has_collective_domain(self, domain_id: str) -> bool:
        return bool(self._query("has_collective_domain", domain_id))

    def domain_members(self, domain_id: str) -> tuple[str, ...]:
        return tuple(self._query("domain_members", domain_id))

    def estimate_move_us(self, src_dev: str, dst_dev: str, bytes: int) -> float:
        return self._query("estimate_move_us", src_dev, dst_dev, _uint(bytes, "bytes", maximum=_U64_MAX))

    def estimate_collective_us(self, domain_id: str, op: str, bytes: int) -> float:
        return self._query("estimate_collective_us", domain_id, op, _uint(bytes, "bytes", maximum=_U64_MAX))

    def estimate_kernel_us(self, dev: str, op: str, limbs: int, logN: int) -> float:
        return self._query("estimate_kernel_us", dev, op, _uint(limbs, "limbs"), _uint(logN, "logN"))


def load_query(target_path, profile_path=None, placement_path=None) -> HwQuery:
    """Load TOML v1 files and hash compact, key-sorted UTF-8 canonical JSON."""
    target, devices, links, domains = _target(target_path)
    profile, costs = _profile(profile_path)
    placement = _placement(placement_path, devices, domains)
    canonical = json.dumps({"target": target, "profile": profile, "placement": placement},
                           sort_keys=True, separators=(",", ":"), allow_nan=False)
    return HwQuery(devices, links, domains, costs, canonical, sha256(canonical.encode("utf-8")).hexdigest())
