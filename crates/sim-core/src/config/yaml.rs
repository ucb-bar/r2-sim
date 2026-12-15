//! The YAML hardware loader (r2sim spec Section 10).
//!
//! A file has the sections `global`, `device` (the root node) and,
//! optionally, `functional`: the backends of the functional plane per FU
//! kind (`units: {dma, atlas, muon}`, lists of backend names, the first
//! the default) and the backends that are not built in (`backends`). An
//! override `functional.units.atlas=[null]` makes the section when the
//! file has none. Every node has the sections `fabric`, `memory`,
//! `compute`, `neutrino` and `children`. A child entry has a `name` and
//! either its sections inline or `config: FILE`, a file
//! (relative to the including file) that holds them; other keys of the
//! entry override the file's (mappings merge key by key, anything else is
//! replaced). A file may instead be `base: FILE` plus `set: [PATH=VALUE,
//! ...]`: the base configuration with overrides. The loader flattens the
//! includes, applies the overrides, resolves names, then builds.
//!
//! Fabric: a bus is a data bus, or a control bus with `control: true`
//! (protocol messages). A **link** is a fabric entry with `topology:
//! link`, `from` and `to` (two buses, usually `$this.x` and `$parent.y`),
//! `bw_bytes`, `beat_bytes`, `latency` and `control` (r2sim spec Section 10.4): full
//! duplex, one resource per direction, `<link>.ab` (from to to) and
//! `<link>.ba`. A data link joins data buses and a control link control
//! buses; every node but the root needs a data link and a control link to
//! its parent's buses. On a bus of the link's own node the link's
//! attachment is named after the link; on another node's bus, after the
//! link's path from that node (`sm1.smsbus_to_clsbus`). `slave`
//! (memories) and `master` (compute, and the Neutrino) are a bus or a
//! list of buses; the default Neutrino master is the node's first control
//! bus and every data bus. A transfer takes the route with the fewest
//! links among them. A cache (a memory with `slave` and `master`) is a
//! link through its port.
//!
//! Every element has a dotted name from the root (`root.gpc0.sm1.atlas`);
//! `$this` and `$parent` in a bus reference name the node being defined
//! and its parent. An override PATH is such a name followed by keys inside
//! the element (`root.gpc0.sm1.atlas.rate.bf16`, `global.msg_latency`);
//! `*` matches any run of characters inside one component, and `[i]`
//! indexes a list. VALUE is YAML.
//!
//! Keys beyond the listing of r2sim spec Section 10.1:
//!
//! * `global`: `msg_latency` (extra cycles per remote-protocol message),
//!   `cocharge` (own | longest),
//!   `check_deps` (true: the dependency check of every read,
//!   [`crate::Sim::set_check_deps`]; default false),
//!   `livelock_cycles` (idle cycles with continuing resends that stop the
//!   run; default 10 x the largest `t_retry` plus the longest route
//!   latency), `flow` (readyvalid | ticket), `hop_queue` (messages one
//!   hop stage holds per protocol class, default 1: a pipeline register,
//!   not a buffer to size), `rv_instruction_costs` (default | zero: with
//!   zero, every instruction class of an RV program costs 0 cycles on every
//!   node, whatever `neutrino.scalar` says; the `nu.*` instructions keep
//!   the Neutrino costs `c_invoke`, `c_wait` and the others).
//! * buses and links: a bus or link without `bw_bytes` is unlimited.
//!   A data bus or data link with `bw_bytes` may have `wr_bytes`: a
//!   separate write channel at that rate (Radiance 2 spec Section 3.4): `<link>.ab.wr`
//!   and `.ba.wr`, `<bus>.<attachment>.in.wr` and `.out.wr` on an
//!   `xbar`, `<bus>.wr` on a `bus`. Writes (a DMA's destination half,
//!   stores, result writes) use it, reads the read channel; without it
//!   one channel carries both.
//! * buses, links and memories (scratch, dram, cache; per bank too):
//!   `block_bytes`, the transaction size (r2sim spec Section 5.4). A DMA chunk, or a
//!   load or store piece, that passes through it ends at the next
//!   multiple of it: the source address bounds the read half of the
//!   route and the source port, the destination address the write half.
//! * nodes: `fidelity` is removed (an error at load): the section
//!   `functional` selects the backends.
//! * `neutrino`: every key of [`NeutrinoConfig`] (`scoreboard`, `execution`, `pending`,
//!   `versions` (default 256), `inbound_refs`, `inbound_invokes`, `outbound_deps`, `outbound_invokes`,
//!   `issue_headroom` (default: the node's number of compute elements),
//!   `max_keys` (the most keys of one task's deps, default 6), `t_retry`,
//!   `c_invoke`, `c_base`, `c_dep`, `c_word` (descriptor assembly),
//!   `c_plan` (per planned task), `c_wait`, `c_version`, `c_vreset`, `c_complete`,
//!   `c_load`, `c_store`, `c_spawn`, `c_resolve`, `scalar_rate`,
//!   `complete_rate`, `imem_bytes`, `scratch_bytes`, `scratch_latency`,
//!   `scratch_port_bytes`, `idma_latency`, `idma_bytes`, and `scalar`: the cycles of the instruction
//!   classes of an RV program, `alu`, `branch_taken`, `branch`, `load`,
//!   `store`, `mul`, `div`), and `master`.
//! * compute: `utilization` (tensor and vector), `inflight` (default 1),
//!   `outstanding` (a DMA engine: a cap on chunks issued and not ended,
//!   default none, r2sim spec Section 5.4.1 issue-driven chunks; another PE: chunks
//!   requested ahead, default 1), `burst_bytes` (dma: the chunk size of
//!   every transfer; default no limit; with `outstanding`
//!   set, a warning in [`Built::warnings`] when `(outstanding - 1) x
//!   burst_bytes` does not cover latency x rate of the engine's paths),
//!   `runs_per_cycle` (dma: the runs of a 2D copy, rows or pieces of rows,
//!   that the engine starts per cycle; default 1), `request_rate` (dma:
//!   the pace of the engine's requests in bytes per core cycle; default
//!   none), `tile` (tensor: the output tile [rows, columns], default
//!   [128, 128]).
//! * memories (scratch and dram): `wr_bytes` (a separate write port
//!   `<mem>.wport` charged by write demands; without it `<mem>.port`
//!   serves both directions); `banks: N` (Radiance 2 spec Section 3.1): N
//!   equal contiguous blocks `<mem>.b<i>`, each with its own ports,
//!   latency and attachments; `bw_bytes`, `wr_bytes`, `latency`,
//!   `beat_bytes` and `block_bytes` are per bank, and `bank: {b<i>:
//!   {...}}` overrides them for one bank (an override PATH
//!   `<mem>.b<i>.<key>` or `<mem>.b*.<key>` writes there).
//! * a scratch memory: `cache: {of: <dram memory>, line_bytes: L,
//!   sector_bytes: S}` (S optional: valid and dirty bits per sector) (an
//!   experiment, `sim::cache`): its banks (slices) cache that DRAM; DRAM
//!   bank (channel) c is cached by slice c mod slices, in lines of L
//!   bytes (default 256), each slice holding its bank's bytes / L lines.
//! * links: `hash: {range, to_range, index, drop}` (Radiance 2 spec Section 3.3), ranges
//!   in the node's own space. The node owns `range` (the linear range
//!   programs address); a transfer to it is rewritten onto `to_range`,
//!   which memory blocks behind the link cover exactly. The loader checks
//!   that the rewrite is a bijection. A banked memory whose range is a
//!   hash's `to_range` is found by name at the linear range
//!   ([`Built::memory`]). A compute PE does not address a hashed range.
//!
//! Addressing: an address is [field 1] .. [field n] [offset]. A child's
//! field value is its index among its parent's children plus one; value 0
//! at a level is the parent's own space. With `address.root_bits` R the
//! root's own space is `[0, 2^R)` and every other node's is `2^R` or its
//! fields over `offset_bits` (the fields and the offset fit in R bits). A
//! configuration whose addresses need more granule bits than a key holds
//! ([`crate::abi::KEY_ADDR_BITS`]) is an error. Scratch, dram and sync ranges are
//! offsets inside the node's own space; cache ranges are global. A node
//! owns its scratch, dram and sync ranges. Ownership and blocks are
//! address sets (Neutrino spec Section 2.2): a range that is not a power-of-two size
//! aligned to its base is decomposed into the fewest aligned sets.
//!
//! Rates and sizes: YAML numbers, or strings with a rational ("2/3") or a
//! unit ("512 KiB").

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use nu_model::{Addr, AddressHash, DepConfig, NeutrinoId, Range};
use serde::Deserialize;
use serde_yaml::{Mapping, Value};

use super::{MemBlock, NeutrinoConfig, PeConfig, PeParams};
use crate::profile::{Dtype, PeId, ProfileRegistry};
use crate::resource::{Kind, ResourceId};
use crate::sim::Sim;
use crate::time::Ratio;
use crate::topology::{AttachId, BusId, BusTopology, Lane};

/// A configuration that cannot be loaded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfigError(pub String);

impl std::fmt::Display for ConfigError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ConfigError {}

fn err<T>(msg: impl Into<String>) -> Result<T, ConfigError> {
    Err(ConfigError(msg.into()))
}

// ---- loading, includes and overrides ----

fn read(path: &Path) -> Result<Value, ConfigError> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| ConfigError(format!("{}: {e}", path.display())))?;
    serde_yaml::from_str(&text).map_err(|e| ConfigError(format!("{}: {e}", path.display())))
}

fn dir_of(path: &Path) -> PathBuf {
    path.parent()
        .map_or_else(|| PathBuf::from("."), Path::to_path_buf)
}

/// The expanded tree of a parsed file in `dir`, and its overrides.
fn expand(mut v: Value, dir: &Path) -> Result<(Value, Vec<String>), ConfigError> {
    let map = v
        .as_mapping_mut()
        .ok_or_else(|| ConfigError("a configuration is a mapping".into()))?;
    let sets = match map.remove("set") {
        None => Vec::new(),
        Some(s) => serde_yaml::from_value(s).map_err(|e| ConfigError(format!("set: {e}")))?,
    };
    if let Some(base) = map.remove("base") {
        let Some(base) = base.as_str() else {
            return err("base is a file name");
        };
        if !map.is_empty() {
            return err("a file with base has only base and set");
        }
        let path = dir.join(base);
        let (tree, mut base_sets) = expand(read(&path)?, &dir_of(&path))?;
        base_sets.extend(sets);
        return Ok((tree, base_sets));
    }
    if let Some(device) = map.get_mut("device") {
        expand_node(device, dir)?;
    }
    Ok((v, sets))
}

/// Replaces every child entry with `config` by the included sections plus
/// the entry's own keys, recursively.
fn expand_node(node: &mut Value, dir: &Path) -> Result<(), ConfigError> {
    let Some(children) = node.get_mut("children").and_then(Value::as_sequence_mut) else {
        return Ok(());
    };
    for c in children {
        let Some(entry) = c.as_mapping_mut() else {
            return err("a child entry is a mapping");
        };
        let child_dir = match entry.remove("config") {
            None => dir.to_path_buf(),
            Some(f) => {
                let Some(f) = f.as_str() else {
                    return err("config is a file name");
                };
                let path = dir.join(f);
                let Value::Mapping(mut inc) = read(&path)? else {
                    return err(format!("{}: not a mapping", path.display()));
                };
                if inc.contains_key("name") {
                    return err(format!(
                        "{}: the name comes from the parent's entry",
                        path.display()
                    ));
                }
                for (k, v) in std::mem::take(entry) {
                    merge(&mut inc, k, v);
                }
                *entry = inc;
                dir_of(&path)
            }
        };
        expand_node(c, &child_dir)?;
    }
    Ok(())
}

/// Sets key `k` of `m` to `v`; two mappings merge key by key.
fn merge(m: &mut Mapping, k: Value, v: Value) {
    match (m.get_mut(&k), v) {
        (Some(Value::Mapping(old)), Value::Mapping(new)) => {
            for (k2, v2) in new {
                merge(old, k2, v2);
            }
        }
        (_, v) => {
            m.insert(k, v);
        }
    }
}

/// One override path component: a name pattern and list indexes.
struct Seg {
    key: String,
    idx: Vec<usize>,
}

fn parse_path(path: &str) -> Result<Vec<Seg>, ConfigError> {
    path.split('.')
        .map(|part| {
            let (key, rest) = part.split_once('[').unwrap_or((part, ""));
            let mut idx = Vec::new();
            for i in rest.split('[').filter(|s| !s.is_empty()) {
                let n = i
                    .strip_suffix(']')
                    .and_then(|n| n.parse().ok())
                    .ok_or_else(|| ConfigError(format!("bad index in {path:?}")))?;
                idx.push(n);
            }
            if key.is_empty() {
                return err(format!("empty component in {path:?}"));
            }
            Ok(Seg {
                key: key.to_string(),
                idx,
            })
        })
        .collect()
}

/// `*` in `pat` matches any run of characters.
fn glob(pat: &str, s: &str) -> bool {
    let parts: Vec<&str> = pat.split('*').collect();
    if parts.len() == 1 {
        return pat == s;
    }
    let (first, last) = (parts[0], parts[parts.len() - 1]);
    if !s.starts_with(first) || !s.ends_with(last) || s.len() < first.len() + last.len() {
        return false;
    }
    let mut rest = &s[first.len()..s.len() - last.len()];
    for p in &parts[1..parts.len() - 1] {
        match rest.find(p) {
            Some(i) => rest = &rest[i + p.len()..],
            None => return false,
        }
    }
    true
}

fn descend<'a>(v: &'a mut Value, idx: &[usize]) -> Option<&'a mut Value> {
    match idx.split_first() {
        None => Some(v),
        Some((&i, rest)) => descend(v.as_sequence_mut()?.get_mut(i)?, rest),
    }
}

/// Sets `v` at the keys `segs` below the mapping `t`; returns the number of
/// places set. A missing last key without `*` or `[i]` is added, directly
/// in `t` only when `insert` is true (`t` was named without `*`).
fn set_in_map(t: &mut Mapping, segs: &[Seg], v: &Value, insert: bool) -> usize {
    let (seg, rest) = (&segs[0], &segs[1..]);
    let keys: Vec<Value> = t
        .keys()
        .filter(|k| k.as_str().is_some_and(|k| glob(&seg.key, k)))
        .cloned()
        .collect();
    let mut n = 0;
    for k in keys {
        let Some(cur) = descend(t.get_mut(&k).expect("key"), &seg.idx) else {
            continue;
        };
        if rest.is_empty() {
            *cur = v.clone();
            n += 1;
        } else if let Some(sub) = cur.as_mapping_mut() {
            n += set_in_map(sub, rest, v, true);
        }
    }
    if insert && n == 0 && rest.is_empty() && seg.idx.is_empty() && !seg.key.contains('*') {
        t.insert(Value::String(seg.key.clone()), v.clone());
        n = 1;
    }
    n
}

/// Sets `v` at `segs` in the root's `functional` section, which the
/// override makes when the file has none (and the mappings on the path).
fn set_functional(tree: &mut Value, segs: &[Seg], v: &Value) -> usize {
    let Some(root) = tree.as_mapping_mut() else {
        return 0;
    };
    let mut cur = root
        .entry(Value::String("functional".into()))
        .or_insert_with(|| Value::Mapping(Mapping::new()));
    for seg in &segs[..segs.len() - 1] {
        if !seg.idx.is_empty() || seg.key.contains('*') {
            return 0;
        }
        let Some(m) = cur.as_mapping_mut() else {
            return 0;
        };
        cur = m
            .entry(Value::String(seg.key.clone()))
            .or_insert_with(|| Value::Mapping(Mapping::new()));
    }
    match cur.as_mapping_mut() {
        Some(m) => set_in_map(m, &segs[segs.len() - 1..], v, true),
        None => 0,
    }
}

/// True when `seg` names banks of a banked memory: `b<i>` or `b*`.
fn is_bank_key(seg: &Seg) -> bool {
    let k = &seg.key;
    seg.idx.is_empty()
        && (k == "b*"
            || k.strip_prefix('b')
                .is_some_and(|i| !i.is_empty() && i.bytes().all(|b| b.is_ascii_digit())))
}

/// Sets `v` at `segs[1..]` in the per-bank overrides (`bank: {b<i>:
/// ...}`) of the banked memory `mem`, for every bank that `segs[0]`
/// names.
fn set_in_banks(mem: &mut Value, segs: &[Seg], v: &Value) -> usize {
    let Some(banks) = mem.get("banks").and_then(Value::as_u64) else {
        return 0;
    };
    let Some(map) = mem.as_mapping_mut() else {
        return 0;
    };
    let table = map
        .entry(Value::String("bank".into()))
        .or_insert_with(|| Value::Mapping(Mapping::new()));
    let Some(table) = table.as_mapping_mut() else {
        return 0;
    };
    let mut n = 0;
    for i in 0..banks {
        let name = format!("b{i}");
        if !glob(&segs[0].key, &name) {
            continue;
        }
        let entry = table
            .entry(Value::String(name))
            .or_insert_with(|| Value::Mapping(Mapping::new()));
        if let Some(m) = entry.as_mapping_mut() {
            n += set_in_map(m, &segs[1..], v, true);
        }
    }
    n
}

fn name_of(v: &Value) -> Option<&str> {
    v.get("name").and_then(Value::as_str)
}

/// Sets `v` at `segs` below node `node`: a child, an element of `fabric`,
/// `memory` or `compute`, or a key of the node. `literal`: the node was
/// named without `*`.
fn set_in_node(node: &mut Value, segs: &[Seg], v: &Value, literal: bool) -> usize {
    let (seg, rest) = (&segs[0], &segs[1..]);
    let mut n = 0;
    let Some(map) = node.as_mapping_mut() else {
        return 0;
    };
    for list in ["children", "fabric", "memory", "compute"] {
        let Some(items) = map.get_mut(list).and_then(Value::as_sequence_mut) else {
            continue;
        };
        for item in items {
            if !name_of(item).is_some_and(|name| glob(&seg.key, name)) {
                continue;
            }
            if rest.is_empty() {
                continue;
            }
            let literal = !seg.key.contains('*');
            n += if list == "children" {
                set_in_node(item, rest, v, literal)
            } else if list == "memory" && rest.len() > 1 && is_bank_key(&rest[0]) {
                set_in_banks(item, rest, v)
            } else {
                item.as_mapping_mut()
                    .map_or(0, |m| set_in_map(m, rest, v, literal))
            };
        }
    }
    if n == 0 && !["children", "fabric", "memory", "compute", "name"].contains(&seg.key.as_str()) {
        n += set_in_map(map, segs, v, literal);
    }
    n
}

/// Applies the override `s` ("PATH=VALUE") to the expanded tree.
fn apply_set(tree: &mut Value, s: &str) -> Result<(), ConfigError> {
    let (path, value) = s
        .split_once('=')
        .ok_or_else(|| ConfigError(format!("override {s:?} is not PATH=VALUE")))?;
    let value = value.trim();
    let v: Value = serde_yaml::from_str(value).unwrap_or_else(|_| Value::String(value.to_string()));
    let segs = parse_path(path.trim())?;
    let n = if segs[0].key == "functional" && segs.len() > 1 {
        set_functional(tree, &segs[1..], &v)
    } else if segs[0].key == "global" && segs.len() > 1 {
        tree.get_mut("global")
            .and_then(Value::as_mapping_mut)
            .map_or(0, |g| set_in_map(g, &segs[1..], &v, true))
    } else {
        match tree.get_mut("device") {
            Some(d)
                if name_of(d).is_some_and(|name| glob(&segs[0].key, name)) && segs.len() > 1 =>
            {
                set_in_node(d, &segs[1..], &v, !segs[0].key.contains('*'))
            }
            _ => 0,
        }
    };
    if n == 0 {
        return err(format!("override {s:?}: nothing matches {path:?}"));
    }
    Ok(())
}

// ---- the schema ----

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct File {
    global: Global,
    device: NodeSec,
    functional: Option<FunctionalConfig>,
}

/// The `functional` section of the root configuration: the backends of
/// the FU kinds of the functional plane.
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FunctionalConfig {
    /// The backends that are not built in, by name: each with its `lib`
    /// (a plug-in) and its own keys.
    #[serde(default)]
    pub backends: std::collections::BTreeMap<String, Mapping>,
    /// Per FU kind, the backends the run can select; the first is the
    /// default.
    #[serde(default)]
    pub units: UnitsConfig,
}

/// The lists of `functional.units`; a kind that is absent keeps the list
/// of the run's default. YAML reads `null` in a list as no value: it names
/// the backend `null`.
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UnitsConfig {
    #[serde(default, deserialize_with = "backend_names")]
    pub dma: Option<Vec<String>>,
    #[serde(default, deserialize_with = "backend_names")]
    pub atlas: Option<Vec<String>>,
    #[serde(default, deserialize_with = "backend_names")]
    pub muon: Option<Vec<String>>,
}

/// A list of backend names, where a YAML null is the name `null`.
fn backend_names<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Option<Vec<String>>, D::Error> {
    let names: Vec<Option<String>> = Deserialize::deserialize(d)?;
    Ok(Some(
        names
            .into_iter()
            .map(|n| n.unwrap_or_else(|| "null".into()))
            .collect(),
    ))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Global {
    neutrino_granule: u64,
    clock_ghz: Option<f64>,
    #[serde(default = "default_msg_bytes")]
    msg_bytes: u64,
    #[serde(default)]
    msg_latency: u64,
    /// "readyvalid" (default) or "ticket".
    flow: Option<String>,
    /// Messages a hop stage holds (a pipeline register; default 1).
    hop_queue: Option<usize>,
    cocharge: Option<String>,
    livelock_cycles: Option<u64>,
    /// Check that every read follows its writer through the declared
    /// ordering (default false; [`crate::Sim::set_check_deps`]).
    #[serde(default)]
    check_deps: bool,
    /// "default" or "zero": the instructions of RV programs at their
    /// `neutrino.scalar` costs, or at 0 cycles on every node.
    rv_instruction_costs: Option<String>,
    address: AddrSec,
}

fn default_msg_bytes() -> u64 {
    64
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct AddrSec {
    /// The root's own space `[0, 2^root_bits)`; the other nodes' spaces
    /// then lie in `[2^root_bits, 2^(root_bits + 1))`. Without it every
    /// node's space, the root's too, is its field values over
    /// `offset_bits`.
    root_bits: Option<u32>,
    #[serde(default)]
    fields: Vec<FieldSec>,
    offset_bits: u32,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct FieldSec {
    #[allow(dead_code)]
    name: String,
    bits: u32,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct NodeSec {
    name: String,
    #[serde(default)]
    fabric: Vec<BusSec>,
    #[serde(default)]
    memory: Vec<MemSec>,
    #[serde(default)]
    compute: Vec<CompSec>,
    neutrino: Option<NuSec>,
    #[serde(default)]
    children: Vec<NodeSec>,
    /// Removed: present (with any value, `null` too) is an error at load.
    #[serde(default, deserialize_with = "present")]
    fidelity: bool,
}

/// True for a key that is present, whatever its value.
fn present<'de, D: serde::Deserializer<'de>>(d: D) -> Result<bool, D::Error> {
    Value::deserialize(d).map(|_| true)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct BusSec {
    name: String,
    topology: Option<String>,
    bw_bytes: Option<Num>,
    #[serde(default)]
    latency: u64,
    /// A control bus (protocol messages).
    #[serde(default)]
    control: bool,
    /// Beat of the bus's ports or shared lane, or of a link's two
    /// directions (default 64).
    beat_bytes: Option<Num>,
    /// Clock ratio to the core clock: an integer or "p/q" (default 1).
    clock: Option<Num>,
    /// A data link's pool for the data in flight into its node (Section
    /// 5.4, data-path rule 7), in bytes.
    inflight_bytes: Option<Num>,
    /// The hold of the pool: `link` (default), `round_trip` or
    /// `round_trip_hit` (a round trip in which a cache miss is held as a
    /// hit).
    inflight_hold: Option<String>,
    /// A round-trip hold's extension past the data's arrival at the
    /// requester, in core cycles (default 0): the requester's own load path
    /// up to the data's use.
    inflight_tail: Option<u64>,
    /// Transaction size: transfers through it are cut at its multiples.
    block_bytes: Option<Num>,
    /// The rate of a separate write channel (data buses and links with
    /// `bw_bytes`; Radiance 2 spec Section 3.4).
    wr_bytes: Option<Num>,
    /// A link's two buses (`topology: link` only).
    from: Option<String>,
    to: Option<String>,
    /// A link's address rewrite (Radiance 2 spec Section 3.3).
    hash: Option<HashSec>,
}

/// `hash` of a link: ranges relative to the node's own space, like scratch
/// and dram ranges.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct HashSec {
    range: [Num; 2],
    to_range: [Num; 2],
    index: Vec<Num>,
    drop: Option<Vec<u32>>,
}

/// A bus reference or a list of them.
#[derive(Deserialize, Clone)]
#[serde(untagged)]
enum Buses {
    One(String),
    Many(Vec<String>),
}

impl Buses {
    fn list(&self) -> Vec<&str> {
        match self {
            Buses::One(s) => vec![s.as_str()],
            Buses::Many(v) => v.iter().map(String::as_str).collect(),
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct MemSec {
    name: String,
    #[serde(rename = "type")]
    kind: String,
    #[serde(default)]
    addr: Vec<[Num; 2]>,
    bw_bytes: Option<Num>,
    #[serde(default)]
    latency: u64,
    slave: Option<Buses>,
    master: Option<String>,
    /// Beat of the port (default 64).
    beat_bytes: Option<Num>,
    /// Clock ratio of the ports to the core clock (default 1).
    clock: Option<Num>,
    /// Transaction size of the port: transfers are cut at its multiples.
    block_bytes: Option<Num>,
    /// Rate of a separate write port; without it the port serves both
    /// directions.
    wr_bytes: Option<Num>,
    /// Equal contiguous blocks of a banked memory (default 1).
    banks: Option<u64>,
    /// Per-bank overrides, by bank name (`b0`, `b1`, ...).
    #[serde(default)]
    bank: HashMap<String, BankSec>,
    /// This scratch memory caches a DRAM (an experiment; `sim::cache`).
    cache: Option<CacheKeySec>,
    /// A scratch or tmem memory built of SRAM macros (an experiment;
    /// `sim::macros`).
    macros: Option<MacrosSec>,
    /// A tmem: `free` lifts the access rules of the tmem model (default
    /// `strict`).
    rules: Option<String>,
}

/// `macros: {banks, subbanks, width_bytes, bank_bytes, swizzle}` on a
/// scratch or tmem memory (`sim::macros`): `banks` (default 1) vertical
/// banks of `bank_bytes` (default: the range / banks), each of `subbanks`
/// macros with ports of `width_bytes`, and the offset ranges whose subbank
/// is swizzled.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct MacrosSec {
    banks: Option<u64>,
    subbanks: u64,
    width_bytes: u64,
    bank_bytes: Option<Num>,
    #[serde(default)]
    swizzle: Vec<[Num; 2]>,
}

/// `cache: {of: <dram>, line_bytes: L}` on a scratch memory.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CacheKeySec {
    of: String,
    /// Line size in bytes (default 256), a power of two.
    line_bytes: Option<u64>,
    /// Sector size in bytes, a power of two dividing the line into at most
    /// 64 sectors (default: none, one sector per line).
    sector_bytes: Option<u64>,
}

/// The keys of one bank that can differ from the memory's.
#[derive(Deserialize, Default)]
#[serde(deny_unknown_fields)]
struct BankSec {
    bw_bytes: Option<Num>,
    wr_bytes: Option<Num>,
    latency: Option<u64>,
    beat_bytes: Option<Num>,
    clock: Option<Num>,
    block_bytes: Option<Num>,
}

/// The write channel's rate (`wr_bytes`) of bus or link `name`: only on a
/// data bus or link with `bw_bytes` (Radiance 2 spec Section 3.4).
fn wr_of(b: &BusSec, name: &str) -> Result<Option<Ratio>, ConfigError> {
    let Some(w) = &b.wr_bytes else {
        return Ok(None);
    };
    if b.control {
        return err(format!("{name}: wr_bytes on a control bus or link"));
    }
    if b.bw_bytes.is_none() {
        return err(format!(
            "{name}: wr_bytes needs bw_bytes (an unlimited bus or link has one channel)"
        ));
    }
    Ok(Some(w.rate()?))
}

/// `block_bytes` of `name`, if set: a power of two (r2sim spec Section 5.4: one grid
/// per route half then holds every boundary of the half).
fn block_of(b: &Option<Num>, name: &str) -> Result<Option<u64>, ConfigError> {
    match b {
        None => Ok(None),
        Some(n) => match n.bytes()? {
            v if v.is_power_of_two() => Ok(Some(v)),
            v => err(format!("{name}: block_bytes {v} is not a power of two")),
        },
    }
}

#[derive(Deserialize, Default)]
#[serde(deny_unknown_fields)]
struct NuSec {
    scoreboard: Option<usize>,
    execution: Option<usize>,
    pending: Option<usize>,
    versions: Option<usize>,
    inbound_refs: Option<usize>,
    outbound_deps: Option<usize>,
    outbound_invokes: Option<usize>,
    inbound_invokes: Option<usize>,
    issue_headroom: Option<usize>,
    max_keys: Option<usize>,
    t_retry: Option<u64>,
    c_invoke: Option<u64>,
    c_base: Option<u64>,
    c_dep: Option<u64>,
    c_word: Option<u64>,
    c_plan: Option<u64>,
    c_wait: Option<u64>,
    c_version: Option<u64>,
    c_vreset: Option<u64>,
    c_complete: Option<u64>,
    c_load: Option<u64>,
    c_store: Option<u64>,
    c_spawn: Option<u64>,
    c_resolve: Option<u64>,
    scalar_rate: Option<Num>,
    complete_rate: Option<Num>,
    master: Option<Buses>,
    /// Data width as a master: loads, stores, messages (default 64).
    beat_bytes: Option<Num>,
    imem_bytes: Option<Num>,
    scratch_bytes: Option<Num>,
    scratch_latency: Option<u64>,
    scratch_port_bytes: Option<Num>,
    idma_latency: Option<u64>,
    idma_bytes: Option<Num>,
    scalar: Option<ScalarSec>,
}

/// `neutrino.scalar`: cycles per instruction class of an RV program.
#[derive(Deserialize, Default)]
#[serde(deny_unknown_fields)]
struct ScalarSec {
    alu: Option<u64>,
    branch_taken: Option<u64>,
    branch: Option<u64>,
    load: Option<u64>,
    store: Option<u64>,
    mul: Option<u64>,
    div: Option<u64>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CompSec {
    name: String,
    #[serde(rename = "type")]
    kind: String,
    #[serde(default)]
    rate: HashMap<String, Num>,
    quantize: Option<String>,
    operand_reuse: Option<String>,
    acc_buffer: Option<Num>,
    /// Tensor: the array's operand read port in bytes per cycle, charged
    /// with the A and B bytes read from a block that is not a tmem
    /// (default: none).
    port_bytes: Option<Num>,
    /// DMA: the chunk size of every transfer (default: no limit, a
    /// transfer is one chunk).
    burst_bytes: Option<Num>,
    /// Tensor: the output tile [rows, columns] (default [128, 128]).
    tile: Option<[u64; 2]>,
    /// DMA: the runs (rows or pieces of rows of a 2D copy) the engine
    /// starts per cycle (default 1).
    runs_per_cycle: Option<u64>,
    /// DMA: the pace of the engine's requests in bytes per core cycle
    /// (default: no pace).
    request_rate: Option<Num>,
    /// Data width as a master (default 64): a DMA engine moves at most
    /// one beat per cycle, an Atlas or a Muon reads its local memory in
    /// beats of this size (or of the port's, if smaller).
    beat_bytes: Option<Num>,
    /// Clock ratio to the core clock (default 1).
    clock: Option<Num>,
    overhead: Option<u64>,
    /// A vector unit's lanes: the words of one access (the access pattern
    /// of SRAM macro arrays, `sim::macros`; default 16).
    lanes: Option<u64>,
    utilization: Option<Num>,
    latency: Option<u64>,
    inflight: Option<u32>,
    outstanding: Option<u32>,
    master: Option<Buses>,
}

/// A number: a YAML integer or float, or a string with a unit or a ratio.
#[derive(Deserialize, Clone, Debug)]
#[serde(untagged)]
enum Num {
    Int(u64),
    Float(f64),
    Str(String),
}

impl Num {
    fn bytes(&self) -> Result<u64, ConfigError> {
        match self {
            Num::Int(n) => Ok(*n),
            Num::Float(f) => err(format!("size {f} is not an integer")),
            Num::Str(s) => parse_size(s),
        }
    }

    fn rate(&self) -> Result<Ratio, ConfigError> {
        match self {
            Num::Int(n) if *n > 0 => Ok(Ratio::int(*n)),
            Num::Int(_) => err("rate 0"),
            Num::Float(f) => parse_rate(&f.to_string()),
            Num::Str(s) => parse_rate(s),
        }
    }
}

fn opt_rate(n: &Option<Num>) -> Result<Option<Ratio>, ConfigError> {
    n.as_ref().map(Num::rate).transpose()
}

/// "4096", "0x1000", "0x1_0000", "512 KiB", "1 GiB".
pub(crate) fn parse_size(s: &str) -> Result<u64, ConfigError> {
    let t = s.trim().replace('_', "");
    if let Some(h) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        return u64::from_str_radix(h, 16).or_else(|_| err(format!("bad hex size {s:?}")));
    }
    let (num, unit) = match t.find(|c: char| !c.is_ascii_digit()) {
        Some(i) => (&t[..i], t[i..].trim()),
        None => (t.as_str(), ""),
    };
    let n: u64 = num.parse().or_else(|_| err(format!("bad size {s:?}")))?;
    let mul = match unit {
        "" | "B" => 1,
        "KiB" => 1 << 10,
        "MiB" => 1 << 20,
        "GiB" => 1 << 30,
        _ => return err(format!("bad size unit in {s:?}")),
    };
    Ok(n * mul)
}

/// "64", "64 B/cycle", "0.5", "2/3 lane-op/cycle".
pub(crate) fn parse_rate(s: &str) -> Result<Ratio, ConfigError> {
    let num = s.split_whitespace().next().unwrap_or("");
    let bad = || ConfigError(format!("bad rate {s:?}"));
    let r = if let Some((a, b)) = num.split_once('/') {
        Ratio::new(a.parse().map_err(|_| bad())?, b.parse().map_err(|_| bad())?)
    } else if let Some((i, f)) = num.split_once('.') {
        let den = 10u64.pow(f.len() as u32);
        let whole: u64 = if i.is_empty() {
            0
        } else {
            i.parse().map_err(|_| bad())?
        };
        let frac: u64 = f.parse().map_err(|_| bad())?;
        Ratio::new(whole * den + frac, den)
    } else {
        Ratio::int(num.parse().map_err(|_| bad())?)
    };
    if r.num == 0 {
        return Err(bad());
    }
    Ok(r)
}

// ---- the built simulation ----

/// What an attachment connects (for a tracer's manifest).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Component {
    Memory,
    Neutrino,
    Link,
    Compute,
}

/// How an attachment takes part in transfers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    Master,
    Slave,
    Both,
}

/// One attachment: the dotted path of what it connects.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AttachInfo {
    pub component: String,
    pub kind: Component,
    pub role: Role,
}

/// One link of the fabric (by `Topology::fabric_links` index).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LinkInfo {
    /// Dotted name: the link entry's, or the cache's.
    pub path: String,
    /// The node whose fabric lists the link (a cache: the cache's node).
    pub node: NeutrinoId,
    pub control: bool,
    /// The cache's index in [`Layout::memories`] when the link is a cache.
    pub cache: Option<usize>,
    /// `bw_bytes`; `None`: unlimited.
    pub rate: Option<Ratio>,
    pub beat: u64,
    pub latency: u64,
    /// The link's address rewrite (absolute ranges).
    pub hash: Option<AddressHash>,
}

/// One memory of the configuration: a block, a cache or a sync range.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemInfo {
    pub path: String,
    pub node: NeutrinoId,
    /// "scratch", "dram", "tmem", "cache" or "sync".
    pub kind: &'static str,
    /// Global address ranges.
    pub ranges: Vec<Range>,
    pub attachments: Vec<AttachId>,
    pub port: Option<ResourceId>,
    /// The write port (`wr_bytes`).
    pub wport: Option<ResourceId>,
    pub latency: u64,
}

/// The names and kinds of the fabric parts, by id: what a tracer needs
/// beside the simulation's own tables.
#[derive(Debug, Clone, Default)]
pub struct Layout {
    /// By `AttachId`.
    pub attachments: Vec<AttachInfo>,
    /// By link index (`Topology::fabric_links`).
    pub links: Vec<LinkInfo>,
    /// The blocks, then the caches, then the sync ranges.
    pub memories: Vec<MemInfo>,
}

/// A simulation built from a configuration, with name lookups by dotted
/// name from the root.
pub struct Built {
    /// The simulation, ready for programs.
    pub sim: Sim,
    /// The clock of the global cycle in GHz (default 1).
    pub clock_ghz: f64,
    /// The fabric parts' names and kinds.
    pub layout: Layout,
    /// Configuration warnings (the configuration is valid).
    pub warnings: Vec<String>,
    /// The `functional` section of the root configuration.
    pub functional: Option<FunctionalConfig>,
    nodes: HashMap<String, NeutrinoId>,
    pes: HashMap<String, PeId>,
    memories: HashMap<String, Range>,
    sync_only: HashMap<NeutrinoId, Range>,
    own: Vec<Range>,
    /// The base of the non-root nodes' spaces: `2^root_bits`, or 0
    /// without a root span.
    node_base: u64,
}

impl Built {
    /// Every PE with its dotted name.
    pub fn pe_paths(&self) -> Vec<(String, PeId)> {
        let mut v: Vec<(String, PeId)> = self.pes.iter().map(|(k, &p)| (k.clone(), p)).collect();
        v.sort_by_key(|x| x.1 .0);
        v
    }

    /// A node by its dotted name ("root.gpc0.sm1").
    pub fn nu(&self, name: &str) -> NeutrinoId {
        *self
            .nodes
            .get(name)
            .unwrap_or_else(|| panic!("no node {name:?}"))
    }

    /// A PE by its dotted name ("root.gpc0.sm1.atlas").
    pub fn pe(&self, name: &str) -> PeId {
        *self
            .pes
            .get(name)
            .unwrap_or_else(|| panic!("no PE {name:?}"))
    }

    /// A PE by its dotted name, if it exists.
    pub fn try_pe(&self, name: &str) -> Option<PeId> {
        self.pes.get(name).copied()
    }

    /// A scratch or dram block by its dotted name, if it exists.
    pub fn try_memory(&self, name: &str) -> Option<Range> {
        self.memories.get(name).copied()
    }

    /// A scratch or dram block's range by its dotted name.
    pub fn memory(&self, name: &str) -> Range {
        *self
            .memories
            .get(name)
            .unwrap_or_else(|| panic!("no memory {name:?}"))
    }

    /// The sync-only range of node `nu`, if it has one.
    pub fn sync_only(&self, nu: NeutrinoId) -> Option<Range> {
        self.sync_only.get(&nu).copied()
    }

    /// The node's own address space (its prefix).
    pub fn own_space(&self, nu: NeutrinoId) -> Range {
        self.own[nu.0 as usize]
    }

    /// The base of the spaces of the nodes other than the root: the
    /// address bit above the root's span (`root_bits`), or 0 without one.
    /// A non-root node's prefix is this base or its address fields.
    pub fn node_base(&self) -> u64 {
        self.node_base
    }

    /// The name of a resource of the built simulation.
    pub fn sim_resource_name(&self, r: ResourceId) -> &str {
        &self.sim.resources().get(r).name
    }
}

/// Builds the configuration in the file `path`, with the overrides `sets`
/// applied after the file's own.
pub fn build_file<S: AsRef<str>>(
    path: &Path,
    sets: &[S],
    profiles: ProfileRegistry,
) -> Result<Built, ConfigError> {
    let (tree, own) = expand(read(path)?, &dir_of(path))?;
    build_tree(tree, &own, sets, profiles)
}

/// Builds the configuration `text`, whose includes are relative to `dir`,
/// with the overrides `sets`.
pub fn build_str<S: AsRef<str>>(
    text: &str,
    dir: &Path,
    sets: &[S],
    profiles: ProfileRegistry,
) -> Result<Built, ConfigError> {
    let v: Value = serde_yaml::from_str(text).map_err(|e| ConfigError(e.to_string()))?;
    let (tree, own) = expand(v, dir)?;
    build_tree(tree, &own, sets, profiles)
}

/// Builds the configuration `text` without includes or overrides.
pub fn build(text: &str, profiles: ProfileRegistry) -> Result<Built, ConfigError> {
    build_str::<&str>(text, Path::new("."), &[], profiles)
}

fn build_tree<S: AsRef<str>>(
    mut tree: Value,
    own_sets: &[String],
    sets: &[S],
    profiles: ProfileRegistry,
) -> Result<Built, ConfigError> {
    for s in own_sets {
        apply_set(&mut tree, s)?;
    }
    for s in sets {
        apply_set(&mut tree, s.as_ref())?;
    }
    let file: File = serde_yaml::from_value(tree).map_err(|e| ConfigError(e.to_string()))?;
    Builder::new(file, profiles)?.run()
}

/// Resolves `$this` and `$parent` in a reference made inside node `this`.
fn resolve(name: &str, this: &str, parent: Option<&str>) -> Result<String, ConfigError> {
    if let Some(rest) = name.strip_prefix("$this") {
        return Ok(format!("{this}{rest}"));
    }
    if let Some(rest) = name.strip_prefix("$parent") {
        let Some(p) = parent else {
            return err(format!("{this}: $parent at the root"));
        };
        return Ok(format!("{p}{rest}"));
    }
    Ok(name.to_string())
}

/// The static name of a block's memory type.
fn mem_kind(kind: &str) -> &'static str {
    match kind {
        "scratch" => "scratch",
        "tmem" => "tmem",
        _ => "dram",
    }
}

/// A memory block whose buses are resolved at the end.
struct PendingMem {
    block: MemBlock,
    kind: &'static str,
    slaves: Vec<String>,
}

/// A cache: a link from its slave bus to its master bus through its port.
struct PendingCache {
    name: String,
    node: NeutrinoId,
    ranges: Vec<Range>,
    port: ResourceId,
    slave: String,
    master: String,
    latency: u64,
    /// `block_bytes` of its port (a block of the link).
    block: Option<u64>,
}

/// A node still to build: its section, its parent (id and name), its
/// address field values.
type Pending<'a> = (&'a NodeSec, Option<(NeutrinoId, String)>, Vec<u64>);

struct Builder {
    file: File,
    total_bits: u32,
    built: Built,
    buses: HashMap<String, BusId>,
    mems: Vec<PendingMem>,
    /// `cache` keys: (caching memory, cached DRAM, line bytes).
    cache_keys: Vec<(String, String, u64, Option<u64>)>,
    caches: Vec<PendingCache>,
    /// Sync ranges for the layout, in node order.
    syncs: Vec<MemInfo>,
    /// Scratch memories with their slave bus name and port, for the SMEM
    /// port of compute elements.
    scratch_ports: Vec<(String, String, ResourceId)>,
    /// Per Neutrino, for the table check.
    table_sizes: Vec<TableSizes>,
}

impl Builder {
    fn new(file: File, profiles: ProfileRegistry) -> Result<Self, ConfigError> {
        let g = &file.global;
        let total_bits =
            g.address.offset_bits + g.address.fields.iter().map(|f| f.bits).sum::<u32>();
        check_address(&g.address, total_bits, g.neutrino_granule)?;
        let mut sim = Sim::new(profiles);
        sim.set_msg_bytes(g.msg_bytes);
        sim.set_msg_latency(g.msg_latency);
        match g.cocharge.as_deref() {
            None | Some("own") => {}
            Some("longest") => sim
                .resources_mut()
                .set_cocharge(crate::resource::CoCharge::Longest),
            Some(c) => return err(format!("unknown cocharge {c:?}")),
        }
        match g.flow.as_deref() {
            None | Some("readyvalid") => {}
            Some("ticket") => sim.set_flow(crate::sim::Flow::Ticket),
            Some(f) => return err(format!("unknown flow {f:?} (readyvalid, ticket)")),
        }
        if let Some(n) = g.hop_queue {
            if n == 0 {
                return err("global.hop_queue must be at least 1");
            }
            sim.set_hop_queue(n);
        }
        if let Some(c) = g.livelock_cycles {
            sim.set_livelock_cycles(c);
        }
        if g.check_deps {
            sim.set_check_deps(true);
        }
        match g.rv_instruction_costs.as_deref() {
            None | Some("default" | "zero") => {}
            Some(c) => {
                return err(format!(
                    "unknown rv_instruction_costs {c:?} (default, zero)"
                ))
            }
        }
        let clock_ghz = g.clock_ghz.unwrap_or(1.0);
        let node_base = g.address.root_bits.map_or(0, |r| 1u64 << r);
        Ok(Self {
            file,
            total_bits,
            built: Built {
                sim,
                clock_ghz,
                layout: Layout::default(),
                warnings: Vec::new(),
                functional: None,
                nodes: HashMap::new(),
                pes: HashMap::new(),
                memories: HashMap::new(),
                sync_only: HashMap::new(),
                own: Vec::new(),
                node_base,
            },
            buses: HashMap::new(),
            mems: Vec::new(),
            cache_keys: Vec::new(),
            caches: Vec::new(),
            syncs: Vec::new(),
            scratch_ports: Vec::new(),
            table_sizes: Vec::new(),
        })
    }

    /// Records what the next attachment connects.
    fn note_attach(&mut self, id: AttachId, component: &str, kind: Component, role: Role) {
        let l = &mut self.built.layout.attachments;
        debug_assert_eq!(id.0 as usize, l.len(), "attachments in creation order");
        l.push(AttachInfo {
            component: component.to_string(),
            kind,
            role,
        });
    }

    /// Adds a link and records its two attachments and its path.
    #[allow(clippy::too_many_arguments)]
    fn link(
        &mut self,
        (a, a_name, a_role): (BusId, &str, Role),
        (b, b_name, b_role): (BusId, &str, Role),
        (ab, ba): (Lane, Lane),
        info: LinkInfo,
        kind: Component,
    ) -> (AttachId, AttachId) {
        let first = AttachId(self.built.sim.topology().attachment_count() as u32);
        let second = AttachId(first.0 + 1);
        self.built
            .sim
            .add_link(a, a_name, b, b_name, ab, ba, info.latency);
        self.note_attach(first, &info.path, kind, a_role);
        self.note_attach(second, &info.path, kind, b_role);
        self.built.layout.links.push(info);
        (first, second)
    }

    fn bus(&self, name: &str, what: &str) -> Result<BusId, ConfigError> {
        self.buses
            .get(name)
            .copied()
            .ok_or_else(|| ConfigError(format!("{what}: no bus {name:?}")))
    }

    fn run(mut self) -> Result<Built, ConfigError> {
        self.built.functional = self.file.functional.take();
        let root = std::mem::replace(
            &mut self.file.device,
            NodeSec {
                name: String::new(),
                fabric: Vec::new(),
                memory: Vec::new(),
                compute: Vec::new(),
                neutrino: None,
                children: Vec::new(),
                fidelity: false,
            },
        );
        // Parents before children, in configuration order.
        let mut stack: Vec<Pending> = vec![(&root, None, Vec::new())];
        while let Some((sec, parent, fields)) = stack.pop() {
            let (nu, path) = self.node(sec, parent.as_ref(), &fields)?;
            let max = self
                .file
                .global
                .address
                .fields
                .get(fields.len())
                .map_or(0, |f| (1u64 << f.bits) - 1);
            if sec.children.len() as u64 > max {
                return err(format!("{path}: too many children for its address field"));
            }
            for (i, c) in sec.children.iter().enumerate().rev() {
                let mut f = fields.clone();
                f.push(i as u64 + 1);
                stack.push((c, Some((nu, path.clone())), f));
            }
        }
        let mut caches = Vec::new();
        // (link index, cache number): the cache's memory index is known
        // once the blocks are in the layout.
        let mut cache_links = Vec::new();
        for c in std::mem::take(&mut self.caches) {
            let (a, b) = (self.bus(&c.slave, &c.name)?, self.bus(&c.master, &c.name)?);
            let lane = Some(c.port);
            let short = c.name.rsplit('.').next().unwrap_or(&c.name).to_string();
            let res = self.built.sim.resources();
            let info = LinkInfo {
                path: c.name.clone(),
                node: c.node,
                control: false,
                cache: None,
                rate: res.flow_rate(c.port),
                beat: res.flow(c.port).beat().unwrap_or(DEFAULT_BEAT),
                latency: c.latency,
                hash: None,
            };
            let index = self.built.layout.links.len();
            if let Some(blk) = c.block {
                self.built.sim.set_link_block(index, blk);
            }
            cache_links.push((index, caches.len()));
            let (x, y) = self.link(
                (a, &short, Role::Slave),
                (b, &short, Role::Master),
                (lane, lane),
                info,
                Component::Memory,
            );
            caches.push(MemInfo {
                path: c.name,
                node: c.node,
                kind: "cache",
                ranges: c.ranges,
                attachments: vec![x, y],
                port: Some(c.port),
                wport: None,
                latency: c.latency,
            });
        }
        for m in std::mem::take(&mut self.mems) {
            let mut block = m.block;
            block.kind = m.kind;
            let short = block.name.rsplit('.').next().unwrap_or("").to_string();
            for slave in &m.slaves {
                let bus = self.bus(slave, &block.name)?;
                let id = self.built.sim.attach(bus, &short, true);
                self.note_attach(id, &block.name, Component::Memory, Role::Slave);
                block.attach.push(id);
            }
            self.built.layout.memories.push(MemInfo {
                path: block.name.clone(),
                node: block.owner,
                kind: m.kind,
                ranges: vec![block.range],
                attachments: block.attach.clone(),
                port: Some(block.port),
                wport: block.wport,
                latency: block.load_latency,
            });
            self.built.sim.add_memory(block);
        }
        for (name, of, line, sector) in std::mem::take(&mut self.cache_keys) {
            // The blocks of a memory: the memory, or its banks in order.
            let blocks_of = |m: &str| -> Vec<usize> {
                let mut v: Vec<(u64, usize)> = self
                    .built
                    .sim
                    .memories()
                    .iter()
                    .enumerate()
                    .filter_map(|(i, b)| {
                        if b.name == m {
                            return Some((0, i));
                        }
                        let k = b.name.strip_prefix(m)?.strip_prefix(".b")?.parse().ok()?;
                        Some((k, i))
                    })
                    .collect();
                v.sort();
                v.into_iter().map(|x| x.1).collect()
            };
            let (slices, channels) = (blocks_of(&name), blocks_of(&of));
            let dram = self.built.layout.memories.iter().any(|m| {
                m.kind == "dram" && (m.path == of || m.path.starts_with(&format!("{of}.b")))
            });
            if channels.is_empty() || !dram {
                return err(format!(
                    "{name}: cache of {of:?}, which is not a dram memory"
                ));
            }
            let sizes = |v: &[usize]| -> Vec<u64> {
                v.iter()
                    .map(|&i| self.built.sim.memories()[i].range.len())
                    .collect()
            };
            let ss = sizes(&slices);
            if ss.iter().any(|&x| x != ss[0] || x % line != 0) {
                return err(format!(
                    "{name}: its banks are not equal multiples of line_bytes"
                ));
            }
            self.built
                .sim
                .add_cache(name, line, sector, slices, channels);
        }
        let blocks = self.built.layout.memories.len();
        for (l, c) in cache_links {
            self.built.layout.links[l].cache = Some(blocks + c);
        }
        self.built.layout.memories.extend(caches);
        self.check_hashes()?;
        let syncs = std::mem::take(&mut self.syncs);
        self.built.layout.memories.extend(syncs);
        self.built.sim.finish_fabric().map_err(ConfigError)?;
        check_tables(&self.table_sizes)?;
        self.place_scratches();
        self.built.warnings.extend(check_bursts(&self.built.sim));
        self.built.warnings.extend(check_beats(&self.built.sim));
        Ok(self.built)
    }

    /// The global prefix of every node, and the data scratch of every
    /// node whose scratch is valid ([`crate::abi::data_scratch`]). An
    /// invalid scratch is an error only where a program or the memory
    /// image uses it: some test configurations have none.
    fn place_scratches(&mut self) {
        for i in 0..self.built.own.len() {
            let nu = NeutrinoId(i as u32);
            let scratch = crate::abi::data_scratch(&self.built, nu).ok();
            let prefix = self.built.own[i].base;
            self.built.sim.set_core_space(nu, prefix, scratch);
        }
    }

    /// Adds node `sec` under `parent`; returns its id and name.
    fn node(
        &mut self,
        sec: &NodeSec,
        parent: Option<&(NeutrinoId, String)>,
        fields: &[u64],
    ) -> Result<(NeutrinoId, String), ConfigError> {
        let af = &self.file.global.address;
        if fields.len() > af.fields.len() {
            return err(format!(
                "node {} is deeper than the address fields",
                sec.name
            ));
        }
        let path = match parent {
            None => sec.name.clone(),
            Some((_, p)) => format!("{p}.{}", sec.name),
        };
        let ppath = parent.map(|p| p.1.as_str());
        // Own space: the node's field values, zero below; above the
        // root's space when the root has its own span.
        let mut base = 0u64;
        let mut shift = self.total_bits;
        for (l, f) in af.fields.iter().enumerate() {
            shift -= f.bits;
            if let Some(v) = fields.get(l) {
                base |= v << shift;
            }
        }
        let own = match af.root_bits {
            Some(r) if parent.is_none() => Range::from_len(0, 1u64 << r),
            Some(r) => Range::from_len(1u64 << r | base, 1u64 << af.offset_bits),
            None => Range::from_len(base, 1u64 << af.offset_bits),
        };
        let base = own.base;
        if sec.fidelity {
            return err(format!(
                "{path}: the key fidelity was removed; the section functional selects the backends"
            ));
        }
        // Owned ranges and the sync-only space.
        let mut owned = Vec::new();
        let mut sync = None;
        for m in &sec.memory {
            for [a, b] in &m.addr {
                let (a, b) = (a.bytes()?, b.bytes()?);
                if b <= a {
                    return err(format!("{path}.{}: empty range", m.name));
                }
                let local = matches!(m.kind.as_str(), "scratch" | "dram" | "tmem" | "sync");
                let r = if local {
                    Range::new(base + a, base + b)
                } else {
                    Range::new(a, b)
                };
                if local && !own.covers(&r) {
                    return err(format!("{path}.{}: {r} is outside its space {own}", m.name));
                }
                match m.kind.as_str() {
                    "scratch" | "dram" | "tmem" => owned.push(r),
                    "sync" => {
                        if sync.replace((r, format!("{path}.{}", m.name))).is_some() {
                            return err(format!("{path}: more than one sync range"));
                        }
                        owned.push(r);
                    }
                    _ => {}
                }
            }
        }
        // A hash link's linear range is the node's, like a memory range.
        let mut hashes = Vec::new();
        for b in sec.fabric.iter() {
            let Some(h) = &b.hash else {
                continue;
            };
            let lpath = format!("{path}.{}", b.name);
            if !is_link(b) {
                return err(format!("{lpath}: hash is a key of a link"));
            }
            let abs = |r: &[Num; 2]| -> Result<Range, ConfigError> {
                let (lo, hi) = (r[0].bytes()?, r[1].bytes()?);
                if hi <= lo {
                    return err(format!("{lpath}: empty hash range"));
                }
                Ok(Range::new(base + lo, base + hi))
            };
            let (range, to_range) = (abs(&h.range)?, abs(&h.to_range)?);
            if !own.covers(&range) || !own.covers(&to_range) {
                return err(format!("{lpath}: a hash range is outside its space {own}"));
            }
            let index = h
                .index
                .iter()
                .map(Num::bytes)
                .collect::<Result<Vec<_>, _>>()?;
            let rule = AddressHash::new(range, to_range, index, h.drop.clone())
                .map_err(|e| ConfigError(format!("{lpath}: hash: {e}")))?;
            if let Some(r) = owned.iter().find(|r| r.overlaps(&range)) {
                return err(format!(
                    "{lpath}: memory range {r} overlaps the hash's linear range {range}"
                ));
            }
            owned.push(range);
            hashes.push((b.name.clone(), rule));
        }
        // Address 0 is the null address (2026-10-20): no node owns it, so
        // the key 0 names no producer (it is the fence's).
        if let Some(r) = owned.iter().find(|r| r.contains(Addr(0))) {
            return err(format!(
                "{path}: owned range {r} holds address 0, the null address"
            ));
        }
        // Link resources first, in fabric order (data, then control, as
        // the configurations list them).
        let mut links = Vec::new();
        for b in sec.fabric.iter().filter(|b| is_link(b)) {
            let lpath = format!("{path}.{}", b.name);
            let (Some(from), Some(to)) = (&b.from, &b.to) else {
                return err(format!("{lpath}: a link needs from and to"));
            };
            let rate = opt_rate(&b.bw_bytes)?;
            let beat = beat_of(&b.beat_bytes, &lpath)?;
            let wr = wr_of(b, &lpath)?;
            let r = &mut self.built.sim;
            let ab = r.lane(&format!("{lpath}.ab"), rate);
            let ba = r.lane(&format!("{lpath}.ba"), rate);
            // The write channel of each direction, after the read channel.
            let ab_wr = r.lane(&format!("{lpath}.ab.wr"), wr);
            let ba_wr = r.lane(&format!("{lpath}.ba.wr"), wr);
            let clock = clock_of(&b.clock, &lpath)?;
            for l in [ab, ba, ab_wr, ba_wr].into_iter().flatten() {
                r.resources_mut().set_beat(l, beat);
                r.resources_mut().set_clock(l, clock);
            }
            let ends = (resolve(from, &path, ppath)?, resolve(to, &path, ppath)?);
            links.push((b, lpath, ends, (ab, ba), (ab_wr, ba_wr), rate, beat));
        }
        let Some(nsec) = &sec.neutrino else {
            return err(format!(
                "{path}: no neutrino section (nodes without a Neutrino are not supported yet)"
            ));
        };
        let mut cfg = nu_config(
            &path,
            nsec,
            self.file.global.neutrino_granule,
            sec.compute.len(),
        )?;
        if self.file.global.rv_instruction_costs.as_deref() == Some("zero") {
            cfg.scalar = super::ScalarCosts::ZERO;
        }
        self.table_sizes.push(TableSizes {
            name: path.clone(),
            scoreboard: cfg.tables.scoreboard_capacity,
            execution: cfg.tables.execution_capacity,
            headroom: cfg.tables.issue_headroom,
            inbound: cfg.inbound_invokes,
            outbound: cfg.outbound_invokes,
        });
        let nu = match parent {
            None => self.built.sim.add_neutrino(cfg, &owned),
            Some((p, _)) => self.built.sim.add_child_neutrino(*p, cfg, &owned),
        };
        self.built.own.push(own);
        self.built.nodes.insert(path.clone(), nu);
        if let Some((r, name)) = sync {
            self.built.sim.add_sync_only(r);
            self.built.sync_only.insert(nu, r);
            self.syncs.push(MemInfo {
                path: name,
                node: nu,
                kind: "sync",
                ranges: vec![r],
                attachments: Vec::new(),
                port: None,
                wport: None,
                latency: 0,
            });
        }
        // Buses.
        let mut own_buses = Vec::new();
        for b in sec.fabric.iter().filter(|b| !is_link(b)) {
            let name = format!("{path}.{}", b.name);
            if b.from.is_some() || b.to.is_some() {
                return err(format!("{name}: from and to are link keys"));
            }
            if b.inflight_bytes.is_some() {
                return err(format!("{name}: inflight_bytes is a key of a data link"));
            }
            if b.inflight_hold.is_some() {
                return err(format!("{name}: inflight_hold is a key of a data link"));
            }
            if b.inflight_tail.is_some() {
                return err(format!("{name}: inflight_tail is a key of a data link"));
            }
            let topology = match b.topology.as_deref().unwrap_or("xbar") {
                "xbar" => BusTopology::Xbar,
                "bus" => BusTopology::Shared,
                "ring" => return err(format!("{name}: topology ring is not implemented")),
                t => return err(format!("{name}: unknown topology {t:?} (xbar, bus, link)")),
            };
            let id = self.built.sim.add_bus(
                &name,
                topology,
                opt_rate(&b.bw_bytes)?,
                b.latency,
                b.control,
            );
            let beat = beat_of(&b.beat_bytes, &name)?;
            self.built.sim.set_bus_beat(id, beat);
            self.built.sim.set_bus_clock(id, clock_of(&b.clock, &name)?);
            if let Some(wr) = wr_of(b, &name)? {
                self.built.sim.set_bus_wr(id, wr);
            }
            if let Some(blk) = block_of(&b.block_bytes, &name)? {
                self.built.sim.set_bus_block(id, blk);
            }
            if self.buses.insert(name.clone(), id).is_some() {
                return err(format!("{name}: two buses of this name"));
            }
            own_buses.push((name, id, b.control));
        }
        if !own_buses.iter().any(|b| b.2) || !own_buses.iter().any(|b| !b.2) {
            return err(format!("{path}: needs a data bus and a control bus"));
        }
        // The Neutrino: its control bus (messages) and its data buses (loads
        // and stores).
        let masters: Vec<String> = match &nsec.master {
            Some(m) => m
                .list()
                .into_iter()
                .map(|b| resolve(b, &path, ppath))
                .collect::<Result<_, _>>()?,
            None => {
                let mut v: Vec<String> = own_buses
                    .iter()
                    .filter(|b| b.2)
                    .take(1)
                    .map(|b| b.0.clone())
                    .collect();
                v.extend(own_buses.iter().filter(|b| !b.2).map(|b| b.0.clone()));
                v
            }
        };
        let mut nu_ctl = None;
        let mut nu_data = Vec::new();
        for m in &masters {
            let bus = self.bus(m, &format!("{path}.neutrino"))?;
            let att = self.built.sim.attach(bus, "neutrino", true);
            self.note_attach(att, &path, Component::Neutrino, Role::Both);
            if self.built.sim.topology().bus(bus).control {
                if nu_ctl.replace(att).is_some() {
                    return err(format!("{path}.neutrino: masters two control buses"));
                }
            } else {
                nu_data.push(att);
            }
        }
        let Some(nu_ctl) = nu_ctl else {
            return err(format!("{path}.neutrino: masters no control bus"));
        };
        self.built.sim.set_hub(nu, nu_ctl, nu_data);
        // The links, after the Neutrino's attachments. A child needs a data
        // link and a control link to its parent's buses.
        let mut upward = [false; 2];
        for (b, lpath, (from, to), lanes, (ab_wr, ba_wr), rate, beat) in links {
            let (fb, tb) = (self.bus(&from, &lpath)?, self.bus(&to, &lpath)?);
            let topo = self.built.sim.topology();
            if topo.bus(fb).control != b.control || topo.bus(tb).control != b.control {
                let kind = if b.control { "control" } else { "data" };
                return err(format!("{lpath}: a {kind} link joins two {kind} buses"));
            }
            for bus in [&from, &to] {
                if ppath.is_some_and(|p| bus_node(bus) == p) {
                    upward[b.control as usize] = true;
                }
            }
            let hash = hashes.iter().find(|h| h.0 == b.name).map(|h| h.1.clone());
            let info = LinkInfo {
                path: lpath.clone(),
                node: nu,
                control: b.control,
                cache: None,
                rate,
                beat,
                latency: b.latency,
                hash: hash.clone(),
            };
            let (fname, tname) = (attach_name(&lpath, &from), attach_name(&lpath, &to));
            let index = self.built.layout.links.len();
            self.link(
                (fb, &fname, Role::Both),
                (tb, &tname, Role::Both),
                lanes,
                info,
                Component::Link,
            );
            if let Some(blk) = block_of(&b.block_bytes, &lpath)? {
                self.built.sim.set_link_block(index, blk);
            }
            if let Some(n) = &b.inflight_bytes {
                let bytes = match n {
                    Num::Int(k) if *k > 0 => *k,
                    _ => {
                        return err(format!(
                            "{lpath}: inflight_bytes must be a positive integer"
                        ))
                    }
                };
                if b.control {
                    return err(format!("{lpath}: inflight_bytes on a control link"));
                }
                // The direction into the declaring node: toward the end on
                // one of its own buses (`from` is the link's `a` bus).
                let ab = match (bus_node(&from) == path, bus_node(&to) == path) {
                    (true, false) => false,
                    (false, true) => true,
                    _ => {
                        return err(format!(
                            "{lpath}: inflight_bytes needs a link with one end in its node"
                        ))
                    }
                };
                let (round_trip, hit) = match b.inflight_hold.as_deref() {
                    None | Some("link") => (false, false),
                    Some("round_trip") => (true, false),
                    Some("round_trip_hit") => (true, true),
                    Some(h) => {
                        return err(format!(
                            "{lpath}: inflight_hold {h:?} is not link, round_trip or round_trip_hit"
                        ))
                    }
                };
                if b.inflight_tail.is_some() && !round_trip {
                    return err(format!(
                        "{lpath}: inflight_tail needs inflight_hold: round_trip or round_trip_hit"
                    ));
                }
                self.built.sim.set_link_pool(
                    index,
                    ab,
                    &format!("{lpath}.inflight"),
                    bytes,
                    round_trip,
                );
                if let Some(tail) = b.inflight_tail {
                    self.built.sim.set_link_pool_tail(index, ab, tail);
                }
                if hit {
                    self.built.sim.set_link_pool_hit(index, ab);
                }
            } else if b.inflight_hold.is_some() {
                return err(format!("{lpath}: inflight_hold needs inflight_bytes"));
            } else if b.inflight_tail.is_some() {
                return err(format!("{lpath}: inflight_tail needs inflight_bytes"));
            }
            if ab_wr.is_some() {
                self.built.sim.set_link_wr(index, ab_wr, ba_wr);
            }
            if let Some(h) = hash {
                self.built.sim.add_hash(index, nu, h);
            }
        }
        if parent.is_some() && upward != [true; 2] {
            return err(format!(
                "{path}: a child needs a data link and a control link to its parent's buses"
            ));
        }
        self.memories(sec, &path, ppath, nu, own.base)?;
        self.compute(sec, &path, ppath, nu)?;
        Ok((nu, path))
    }

    fn memories(
        &mut self,
        sec: &NodeSec,
        path: &str,
        ppath: Option<&str>,
        nu: NeutrinoId,
        base: u64,
    ) -> Result<(), ConfigError> {
        for m in &sec.memory {
            let name = format!("{path}.{}", m.name);
            let banked = m.banks.is_some() || !m.bank.is_empty();
            if let Some(c) = &m.cache {
                if m.kind != "scratch" {
                    return err(format!("{name}: only a scratch memory caches a DRAM"));
                }
                let line = c.line_bytes.unwrap_or(256);
                if !line.is_power_of_two() {
                    return err(format!(
                        "{name}: cache line_bytes {line} is not a power of two"
                    ));
                }
                if let Some(sb) = c.sector_bytes {
                    if !sb.is_power_of_two() || sb > line || line / sb > 64 {
                        return err(format!(
                            "{name}: cache sector_bytes {sb} is not a power of two \
                             dividing line_bytes {line} into at most 64 sectors"
                        ));
                    }
                }
                self.cache_keys.push((
                    name.clone(),
                    resolve(&c.of, path, ppath)?,
                    line,
                    c.sector_bytes,
                ));
            }
            if m.kind == "sync" {
                if banked || m.wr_bytes.is_some() || m.block_bytes.is_some() {
                    return err(format!("{name}: a sync range has no banks or ports"));
                }
                continue;
            }
            if !matches!(m.kind.as_str(), "scratch" | "dram" | "tmem")
                && (banked || m.wr_bytes.is_some())
            {
                return err(format!(
                    "{name}: banks and wr_bytes are keys of a scratch, dram or tmem block"
                ));
            }
            if banked {
                self.banked(m, &name, path, ppath, nu, base)?;
                continue;
            }
            let Some(bw) = &m.bw_bytes else {
                return err(format!("{name}: needs bw_bytes"));
            };
            let (port, wport) =
                self.ports(&name, bw, m.wr_bytes.as_ref(), &m.beat_bytes, &m.clock)?;
            let Some(slave) = &m.slave else {
                return err(format!("{name}: needs slave"));
            };
            let slaves: Vec<String> = slave
                .list()
                .into_iter()
                .map(|b| resolve(b, path, ppath))
                .collect::<Result<_, _>>()?;
            match m.kind.as_str() {
                "scratch" | "dram" | "tmem" => {
                    if m.master.is_some() {
                        return err(format!("{name}: only a cache has a master bus"));
                    }
                    let [[a, b]] = m.addr.as_slice() else {
                        return err(format!("{name}: needs exactly one addr range"));
                    };
                    let range = Range::new(base + a.bytes()?, base + b.bytes()?);
                    if let Some(mc) = &m.macros {
                        self.macros(mc, &name, &m.kind, range)?;
                    }
                    if m.kind == "scratch" {
                        for sl in &slaves {
                            self.scratch_ports.push((name.clone(), sl.clone(), port));
                        }
                    }
                    self.built.memories.insert(name.clone(), range);
                    self.mems.push(PendingMem {
                        kind: mem_kind(&m.kind),
                        block: MemBlock {
                            wport,
                            block: block_of(&m.block_bytes, &name)?,
                            free: rules_free(&m, &name)?,
                            ..MemBlock::plain(name, nu, range, port, m.latency)
                        },
                        slaves,
                    });
                }
                "cache" => {
                    let [slave] = slaves.as_slice() else {
                        return err(format!("{name}: a cache is a slave on one bus"));
                    };
                    let Some(master) = &m.master else {
                        return err(format!("{name}: a cache needs master"));
                    };
                    let mut ranges = Vec::new();
                    for [a, b] in &m.addr {
                        ranges.push(Range::new(a.bytes()?, b.bytes()?));
                    }
                    let block = block_of(&m.block_bytes, &name)?;
                    self.caches.push(PendingCache {
                        name,
                        node: nu,
                        ranges,
                        port,
                        slave: slave.clone(),
                        master: resolve(master, path, ppath)?,
                        latency: m.latency,
                        block,
                    });
                }
                k => return err(format!("{name}: unknown memory type {k:?}")),
            }
        }
        Ok(())
    }

    /// Makes memory `name` (of `kind`, at `range`) an array of SRAM macros.
    fn macros(
        &mut self,
        mc: &MacrosSec,
        name: &str,
        kind: &str,
        range: Range,
    ) -> Result<(), ConfigError> {
        if kind == "dram" {
            return err(format!("{name}: macros on a dram memory"));
        }
        let banks = mc.banks.unwrap_or(1);
        let bank_bytes = match &mc.bank_bytes {
            Some(b) => b.bytes()?,
            None => range.len() / banks.max(1),
        };
        if banks == 0 || mc.subbanks == 0 || mc.width_bytes == 0 || bank_bytes == 0 {
            return err(format!("{name}: macros with a 0"));
        }
        let mut swizzle = Vec::new();
        for [a, b] in &mc.swizzle {
            swizzle.push((a.bytes()?, b.bytes()?));
        }
        if !swizzle.is_empty() && !mc.subbanks.is_power_of_two() {
            return err(format!("{name}: a swizzle needs a power-of-two subbanks"));
        }
        self.built.sim.add_macros(crate::sim::macros::MacroConfig {
            name: name.to_string(),
            range: (range.base, range.bound),
            banks,
            subbanks: mc.subbanks,
            width: mc.width_bytes,
            bank_bytes,
            swizzle,
        });
        Ok(())
    }

    /// Every hash link: no memory block overlaps its linear range, and the
    /// blocks inside its physical range cover it exactly, none crossing
    /// its edges. A banked memory whose range is a hash's physical range
    /// is addressed by programs at the linear range (its name maps there).
    fn check_hashes(&mut self) -> Result<(), ConfigError> {
        let links = &self.built.layout.links;
        for l in links.iter() {
            let Some(h) = &l.hash else {
                continue;
            };
            let blocks = self.built.sim.memories();
            if let Some(m) = blocks.iter().find(|m| m.range.overlaps(&h.range)) {
                return err(format!(
                    "{}: memory {} overlaps the hash's linear range {}",
                    l.path, m.name, h.range
                ));
            }
            if let Some(m) = blocks
                .iter()
                .find(|m| m.range.overlaps(&h.to_range) && !h.to_range.covers(&m.range))
            {
                return err(format!(
                    "{}: memory {} crosses the edge of the hash's physical range {}",
                    l.path, m.name, h.to_range
                ));
            }
            let covered: u64 = blocks
                .iter()
                .filter(|m| h.to_range.covers(&m.range))
                .map(|m| m.range.len())
                .sum();
            if covered != h.to_range.len() {
                return err(format!(
                    "{}: the memory blocks cover {covered:#x} of the hash's physical range {} ({:#x} bytes)",
                    l.path,
                    h.to_range,
                    h.to_range.len()
                ));
            }
            for r in self.built.memories.values_mut() {
                if *r == h.to_range {
                    *r = h.range;
                }
            }
        }
        Ok(())
    }

    /// The port of block `name` at `bw` (`<name>.port`) and, with `wr`, its
    /// write port (`<name>.wport`), with their beat.
    fn ports(
        &mut self,
        name: &str,
        bw: &Num,
        wr: Option<&Num>,
        beat: &Option<Num>,
        clock: &Option<Num>,
    ) -> Result<(ResourceId, Option<ResourceId>), ConfigError> {
        let beat = beat_of(beat, name)?;
        let clock = clock_of(clock, name)?;
        let r = self.built.sim.resources_mut();
        let port = r.add_flow(&format!("{name}.port"), Kind::Bandwidth, bw.rate()?);
        r.set_beat(port, beat);
        r.set_clock(port, clock);
        let wport = match wr {
            Some(w) => {
                let id = r.add_flow(&format!("{name}.wport"), Kind::Bandwidth, w.rate()?);
                r.set_beat(id, beat);
                r.set_clock(id, clock);
                Some(id)
            }
            None => None,
        };
        Ok((port, wport))
    }

    /// A banked memory (Radiance 2 spec Section 3.1): N equal contiguous
    /// blocks `<name>.b<i>`, each with its own ports, latency and
    /// attachments. The interleave over them, if any, is a hash link in
    /// front of their bus.
    #[allow(clippy::too_many_arguments)]
    fn banked(
        &mut self,
        m: &MemSec,
        name: &str,
        path: &str,
        ppath: Option<&str>,
        nu: NeutrinoId,
        base: u64,
    ) -> Result<(), ConfigError> {
        let banks = m.banks.unwrap_or(1);
        let [[a, b]] = m.addr.as_slice() else {
            return err(format!("{name}: needs exactly one addr range"));
        };
        let range = Range::new(base + a.bytes()?, base + b.bytes()?);
        if banks == 0 || !range.len().is_multiple_of(banks) {
            return err(format!(
                "{name}: {range} does not split into {banks} equal banks"
            ));
        }
        if m.master.is_some() {
            return err(format!("{name}: only a cache has a master bus"));
        }
        let Some(slave) = &m.slave else {
            return err(format!("{name}: needs slave"));
        };
        let slaves: Vec<String> = slave
            .list()
            .into_iter()
            .map(|b| resolve(b, path, ppath))
            .collect::<Result<_, _>>()?;
        if let Some(k) = m
            .bank
            .keys()
            .find(|k| !(0..banks).any(|i| **k == format!("b{i}")))
        {
            return err(format!("{name}: no bank {k:?}"));
        }
        let size = range.len() / banks;
        let none = BankSec::default();
        for i in 0..banks {
            let bname = format!("{name}.b{i}");
            let o = m.bank.get(&format!("b{i}")).unwrap_or(&none);
            let Some(bw) = o.bw_bytes.as_ref().or(m.bw_bytes.as_ref()) else {
                return err(format!("{bname}: needs bw_bytes"));
            };
            let wr = o.wr_bytes.as_ref().or(m.wr_bytes.as_ref());
            let pick = |own: &Option<Num>, all: &Option<Num>| -> Option<Num> {
                own.clone().or_else(|| all.clone())
            };
            let (port, wport) = self.ports(
                &bname,
                bw,
                wr,
                &pick(&o.beat_bytes, &m.beat_bytes),
                &pick(&o.clock, &m.clock),
            )?;
            if m.kind == "scratch" {
                for sl in &slaves {
                    self.scratch_ports.push((bname.clone(), sl.clone(), port));
                }
            }
            let r = Range::from_len(range.base + i * size, size);
            self.mems.push(PendingMem {
                kind: mem_kind(&m.kind),
                block: MemBlock {
                    banked: true,
                    wport,
                    block: block_of(&pick(&o.block_bytes, &m.block_bytes), &bname)?,
                    free: rules_free(m, &bname)?,
                    ..MemBlock::plain(bname, nu, r, port, o.latency.unwrap_or(m.latency))
                },
                slaves: slaves.clone(),
            });
        }
        self.built.memories.insert(name.to_string(), range);
        Ok(())
    }

    /// The port of the one scratch memory that is a slave on one of
    /// `buses`; `None` when that memory is banked (the profile charges its
    /// banks by address).
    fn smem_port(&self, name: &str, buses: &[String]) -> Result<Option<ResourceId>, ConfigError> {
        let mut found: Vec<&(String, String, ResourceId)> = self
            .scratch_ports
            .iter()
            .filter(|s| buses.contains(&s.1))
            .collect();
        found.dedup_by(|a, b| a.0 == b.0);
        // The banks of one memory count as that memory.
        let memory = |bank: &str| {
            self.mems
                .iter()
                .find(|m| m.block.name == bank && m.block.banked)
                .and_then(|_| bank.rsplit_once(".b").map(|(m, _)| m.to_string()))
        };
        let mems: Vec<Option<String>> = found.iter().map(|s| memory(&s.0)).collect();
        if let Some(Some(first)) = mems.first() {
            if mems.iter().all(|m| m.as_ref() == Some(first)) {
                return Ok(None);
            }
        }
        match found.as_slice() {
            [s] => Ok(Some(s.2)),
            [] => err(format!("{name}: no scratch memory is a slave on {buses:?}")),
            [a, b, ..] => err(format!(
                "{name}: {} and {} are slaves on {buses:?}",
                a.0, b.0
            )),
        }
    }

    fn compute(
        &mut self,
        sec: &NodeSec,
        path: &str,
        ppath: Option<&str>,
        nu: NeutrinoId,
    ) -> Result<(), ConfigError> {
        for c in &sec.compute {
            let name = format!("{path}.{}", c.name);
            let Some(master) = &c.master else {
                return err(format!("{name}: needs master"));
            };
            let masters: Vec<String> = master
                .list()
                .into_iter()
                .map(|b| resolve(b, path, ppath))
                .collect::<Result<_, _>>()?;
            let mut atts = Vec::new();
            for m in &masters {
                let bus = self.bus(m, &name)?;
                let id = self.built.sim.attach(bus, &c.name, false);
                self.note_attach(id, &name, Component::Compute, Role::Master);
                atts.push(id);
            }
            let utilization = || opt_rate(&c.utilization).map(|u| u.unwrap_or(Ratio::ONE));
            let clock = clock_of(&c.clock, &name)?;
            if c.tile.is_some() && c.kind != "tensor" {
                return err(format!("{name}: tile is a tensor key"));
            }
            if c.port_bytes.is_some() && c.kind != "tensor" {
                return err(format!("{name}: port_bytes is a tensor key"));
            }
            if c.burst_bytes.is_some() && c.kind != "dma" {
                return err(format!("{name}: burst_bytes is a dma key"));
            }
            if c.runs_per_cycle.is_some() && c.kind != "dma" {
                return err(format!("{name}: runs_per_cycle is a dma key"));
            }
            if c.request_rate.is_some() && c.kind != "dma" {
                return err(format!("{name}: request_rate is a dma key"));
            }
            let params = match c.kind.as_str() {
                "tensor" => {
                    let mut rates = Vec::new();
                    for (k, v) in &c.rate {
                        let d = match k.as_str() {
                            "bf16" => Dtype::Bf16,
                            "f32" => Dtype::F32,
                            "fp8" => Dtype::Fp8,
                            "mxfp4" => Dtype::Mxfp4,
                            _ => return err(format!("{name}: unknown data type {k:?}")),
                        };
                        rates.push((d, v.rate()?));
                    }
                    rates.sort_by_key(|r| r.0 as u8);
                    let Some(max) = rates
                        .iter()
                        .map(|r| r.1)
                        .max_by(|a, b| (a.num * b.den).cmp(&(b.num * a.den)))
                    else {
                        return err(format!("{name}: tensor needs rate"));
                    };
                    let array = self.built.sim.resources_mut().add_flow(
                        &format!("{name}.array"),
                        Kind::TensorOps,
                        max,
                    );
                    self.built.sim.resources_mut().set_clock(array, clock);
                    let smem_port = self.smem_port(&name, &masters)?;
                    let smem_wport = self
                        .mems
                        .iter()
                        .find(|m| Some(m.block.port) == smem_port)
                        .and_then(|m| m.block.wport);
                    let quantize = match c.quantize.as_deref().unwrap_or("tile") {
                        "tile" => true,
                        "none" => false,
                        q => return err(format!("{name}: quantize {q:?}")),
                    };
                    let row_panel = match c.operand_reuse.as_deref().unwrap_or("none") {
                        "none" => false,
                        "row_panel" => true,
                        r => return err(format!("{name}: operand_reuse {r:?}")),
                    };
                    let tile = c.tile.unwrap_or([128, 128]);
                    let port = match &c.port_bytes {
                        None => None,
                        Some(b) => {
                            let r = self.built.sim.resources_mut().add_flow(
                                &format!("{name}.port"),
                                Kind::Bandwidth,
                                b.rate()?,
                            );
                            self.built.sim.resources_mut().set_clock(r, clock);
                            Some(r)
                        }
                    };
                    if tile.contains(&0) {
                        return err(format!("{name}: tile {tile:?} has a 0"));
                    }
                    PeParams::Atlas {
                        beat: beat_of(&c.beat_bytes, &name)?,
                        tile,
                        quantize,
                        row_panel,
                        acc_buffer: c
                            .acc_buffer
                            .as_ref()
                            .map(Num::bytes)
                            .transpose()?
                            .unwrap_or(0),
                        array,
                        rates,
                        smem_port,
                        smem_wport,
                        port,
                        utilization: utilization()?,
                        masters: atts.clone(),
                    }
                }
                "vector" => {
                    let Some(ops) = c.rate.get("lane_op") else {
                        return err(format!("{name}: vector needs rate.lane_op"));
                    };
                    let vector = self.built.sim.resources_mut().add_flow(
                        &format!("{name}.vector"),
                        Kind::VectorOps,
                        ops.rate()?,
                    );
                    self.built.sim.resources_mut().set_clock(vector, clock);
                    PeParams::Muon {
                        beat: beat_of(&c.beat_bytes, &name)?,
                        vector,
                        masters: atts,
                        utilization: utilization()?,
                        overhead: c.overhead.unwrap_or(0),
                        lanes: c.lanes.unwrap_or(16).max(1),
                    }
                }
                "dma" => PeParams::Dma {
                    links: Vec::new(),
                    latency: c.latency.unwrap_or(0),
                    masters: atts,
                    beat: beat_of(&c.beat_bytes, &name)?,
                    clock,
                    burst: match &c.burst_bytes {
                        None => None,
                        Some(b) => match b.bytes()? {
                            0 => return err(format!("{name}: burst_bytes 0")),
                            b => Some(b),
                        },
                    },
                    runs_per_cycle: match c.runs_per_cycle.unwrap_or(1) {
                        0 => return err(format!("{name}: runs_per_cycle 0")),
                        n => n,
                    },
                    request_rate: c
                        .request_rate
                        .as_ref()
                        .map(|r| {
                            r.rate().map_err(|_| {
                                ConfigError(format!(
                                    "{name}: request_rate must be a positive rate in bytes per cycle"
                                ))
                            })
                        })
                        .transpose()?,
                },
                k => return err(format!("{name}: unknown compute type {k:?}")),
            };
            let id = self.built.sim.add_pe(
                nu,
                PeConfig {
                    name: name.clone(),
                    max_inflight: c.inflight.unwrap_or(1),
                    max_outstanding: match (c.outstanding, c.kind.as_str()) {
                        (Some(0), _) => return err(format!("{name}: outstanding 0")),
                        (Some(n), _) => n,
                        // A DMA engine streams its chunks; uncapped.
                        (None, "dma") => u32::MAX,
                        (None, _) => 1,
                    },
                    params,
                },
            );
            self.built.pes.insert(name, id);
        }
        Ok(())
    }
}

/// The key `rules` of a memory: true for `free` (a tmem only).
fn rules_free(m: &MemSec, name: &str) -> Result<bool, ConfigError> {
    match (m.rules.as_deref(), m.kind.as_str()) {
        (None, _) | (Some("strict"), "tmem") => Ok(false),
        (Some("free"), "tmem") => Ok(true),
        (Some(r), "tmem") => err(format!("{name}: rules {r:?}")),
        (Some(_), _) => err(format!("{name}: rules is a tmem key")),
    }
}

/// True for a `topology: link` fabric entry.
fn is_link(b: &BusSec) -> bool {
    b.topology.as_deref() == Some("link")
}

/// The path of the node that defines bus `bus` (its name less the last
/// component).
fn bus_node(bus: &str) -> &str {
    bus.rsplit_once('.').map_or("", |(n, _)| n)
}

/// The name of link `link`'s attachment on bus `bus`: the link's path from
/// the bus's node (`smsbus_to_clsbus` on the link's own node,
/// `sm1.smsbus_to_clsbus` on its parent's).
fn attach_name(link: &str, bus: &str) -> String {
    let node = bus_node(bus);
    link.strip_prefix(node)
        .and_then(|r| r.strip_prefix('.'))
        .unwrap_or(link)
        .to_string()
}

/// The default beat of a bus, link, memory port, compute element or
/// Neutrino (r2sim spec Sections 5.2 and 5.6).
const DEFAULT_BEAT: u64 = 64;

/// The `clock` key of `what` (r2sim spec Section 2.1): a positive integer or "p/q",
/// default 1.
fn clock_of(n: &Option<Num>, what: &str) -> Result<Ratio, ConfigError> {
    let bad = || {
        err(format!(
            "{what}: clock must be a positive integer or \"p/q\""
        ))
    };
    match n {
        None => Ok(Ratio::ONE),
        Some(Num::Int(0)) | Some(Num::Float(_)) => bad(),
        Some(Num::Int(k)) => Ok(Ratio::int(*k)),
        Some(Num::Str(s)) => {
            let Some((p, q)) = s.trim().split_once('/') else {
                return bad();
            };
            match (p.trim().parse::<u64>(), q.trim().parse::<u64>()) {
                (Ok(p), Ok(q)) if p > 0 && q > 0 => Ok(Ratio::new(p, q)),
                _ => bad(),
            }
        }
    }
}

/// `beat_bytes` of `what`, or the default.
fn beat_of(b: &Option<Num>, what: &str) -> Result<u64, ConfigError> {
    match b {
        None => Ok(DEFAULT_BEAT),
        Some(n) => match n.bytes()? {
            0 => err(format!("{what}: beat_bytes 0")),
            v => Ok(v),
        },
    }
}

/// The beat check: a master (a DMA engine, a Neutrino) whose beat exceeds
/// every bus it masters cannot use its width (an unlimited bus never
/// limits it).
fn check_beats(sim: &Sim) -> Vec<String> {
    let topo = sim.topology();
    let exceeds = |beat: u64, atts: &[crate::topology::AttachId]| -> Option<f64> {
        let best = atts
            .iter()
            .map(|a| {
                sim.bus_rate(topo.attachment(*a).bus)
                    .map_or(f64::INFINITY, |r| r.to_f64())
            })
            .fold(0.0, f64::max);
        (!atts.is_empty() && (beat as f64) > best).then_some(best)
    };
    let mut out = Vec::new();
    for p in 0..sim.pe_count() {
        let cfg = sim.pe_config(PeId(p as u32));
        if let PeParams::Dma { beat, masters, .. } = &cfg.params {
            if let Some(best) = exceeds(*beat, masters) {
                out.push(format!(
                    "{}: beat_bytes {beat} exceeds every bus it masters (at most {best} B/cycle)",
                    cfg.name
                ));
            }
        }
    }
    for i in 0..topo.len() {
        let nu = NeutrinoId(i as u32);
        let beat = sim.neutrino_config(nu).beat_bytes;
        let mut atts = topo.data_hub(nu).to_vec();
        atts.extend(topo.hub(nu));
        if let Some(best) = exceeds(beat, &atts) {
            out.push(format!(
                "{}.neutrino: beat_bytes {beat} exceeds every bus it masters (at most {best} B/cycle)",
                topo.path_name(nu)
            ));
        }
    }
    out
}

/// The burst check: a DMA engine with `burst_bytes` keeps a path busy
/// only when its chunks in flight cover the path's latency. With k chunks
/// outstanding a transfer moves k bursts per (L + burst / R) cycles, so
/// it reaches the slowest rate R of the path when
/// `(outstanding - 1) x burst_bytes >= L x R`, L the engine latency plus
/// the two route latencies. Checked over every pair of memory blocks the
/// engine can move between; one warning per engine, for its worst pair.
fn check_bursts(sim: &Sim) -> Vec<String> {
    let topo = sim.topology();
    let res = sim.resources();
    let rate = |r: &ResourceId| {
        res.flow_rate(*r)
            .map_or(f64::INFINITY, |q| q.num as f64 / q.den as f64)
    };
    let mut out = Vec::new();
    for p in 0..sim.pe_count() {
        let cfg = sim.pe_config(PeId(p as u32));
        let PeParams::Dma {
            latency,
            masters,
            burst: Some(burst),
            ..
        } = &cfg.params
        else {
            continue;
        };
        let have = (cfg.max_outstanding as u64).saturating_sub(1) * burst;
        // (need, latency, rate, src, dst) of the worst pair.
        let mut worst: Option<(f64, u64, f64, &str, &str)> = None;
        for src in sim.memories() {
            for dst in sim.memories() {
                let (Some(inp), Some(outp)) = (
                    topo.best_path(&src.attach, masters),
                    topo.best_path(masters, &dst.attach),
                ) else {
                    continue;
                };
                let l = latency + inp.latency + outp.latency;
                let r = inp
                    .resources
                    .iter()
                    .chain(&outp.resources)
                    .chain([&src.port, &dst.port])
                    .map(rate)
                    .fold(f64::INFINITY, f64::min);
                let need = l as f64 * r;
                if worst.is_none_or(|w| need > w.0) {
                    worst = Some((need, l, r, &src.name, &dst.name));
                }
            }
        }
        if let Some((need, l, r, s, d)) = worst {
            if (have as f64) < need {
                out.push(format!(
                    "{}: (outstanding - 1) x burst_bytes = ({} - 1) x {burst} = {have} B is less \
                     than latency x rate = {l} x {r} = {need:.0} B ({s} to {d}): the engine \
                     cannot keep the path busy",
                    cfg.name, cfg.max_outstanding
                ));
            }
        }
    }
    out
}

/// The table check of Neutrino spec Section 11.1 (ready/valid): every owner takes at
/// least one invoke into its inbound invoke table, admits one into its
/// scoreboard (execution table above the issue headroom), and every
/// requester can hold one in its outbound invoke table.
/// Checks the address map: the fields and the offset of `total_bits`
/// fit in 64 bits and, with a root span, above it; a key holds the granule
/// address of every global address ([`crate::abi::KEY_ADDR_BITS`]).
fn check_address(af: &AddrSec, total_bits: u32, granule: u64) -> Result<(), ConfigError> {
    if total_bits > 64 {
        return err("address fields and offset exceed 64 bits");
    }
    let bits = match af.root_bits {
        Some(r) if total_bits > r => {
            return err(format!(
                "the node spaces (fields and offset_bits, {total_bits} bits) overlap \
                 the root's: root_bits {r}"
            ))
        }
        Some(r) if r >= 64 => return err(format!("root_bits {r} leaves no address bit above it")),
        Some(r) => r + 1,
        None => total_bits,
    };
    if !granule.is_power_of_two() {
        return err(format!("neutrino_granule {granule} is not a power of two"));
    }
    let key_bits = bits.saturating_sub(granule.trailing_zeros());
    if key_bits > crate::abi::KEY_ADDR_BITS {
        return err(format!(
            "addresses of {bits} bits in granules of {granule} bytes need {key_bits} bits \
             in a key, which has {}",
            crate::abi::KEY_ADDR_BITS
        ));
    }
    Ok(())
}

fn check_tables(nus: &[TableSizes]) -> Result<(), ConfigError> {
    for t in nus {
        if t.inbound < 1 || t.outbound < 1 {
            return err(format!(
                "{}: inbound invokes {} and outbound invokes {} must be at least 1",
                t.name, t.inbound, t.outbound
            ));
        }
        if t.execution <= t.headroom || t.scoreboard < 1 {
            return err(format!(
                "{}: execution table {} must exceed the issue headroom {} (scoreboard {})",
                t.name, t.execution, t.headroom, t.scoreboard
            ));
        }
    }
    Ok(())
}

/// The table sizes of one Neutrino, for [`check_tables`].
struct TableSizes {
    name: String,
    scoreboard: usize,
    execution: usize,
    headroom: usize,
    inbound: usize,
    outbound: usize,
}

/// The Neutrino of node `name` with `pes` PEs (the default issue headroom).
fn nu_config(
    name: &str,
    s: &NuSec,
    granule: u64,
    pes: usize,
) -> Result<NeutrinoConfig, ConfigError> {
    let d = NeutrinoConfig::default();
    let c = d.costs;
    Ok(NeutrinoConfig {
        name: name.to_string(),
        tables: DepConfig {
            scoreboard_capacity: s.scoreboard.unwrap_or(d.tables.scoreboard_capacity),
            execution_capacity: s.execution.unwrap_or(d.tables.execution_capacity),
            pending_capacity: s.pending.unwrap_or(d.tables.pending_capacity),
            version_capacity: s.versions.unwrap_or(d.tables.version_capacity),
            inbound_ref_capacity: s.inbound_refs.unwrap_or(d.tables.inbound_ref_capacity),
            issue_headroom: s.issue_headroom.unwrap_or(pes),
            max_keys: s.max_keys.unwrap_or(d.tables.max_keys),
            granule,
        },
        costs: super::NuCosts {
            invoke: s.c_invoke.unwrap_or(c.invoke),
            desc_base: s.c_base.unwrap_or(c.desc_base),
            desc_dep: s.c_dep.unwrap_or(c.desc_dep),
            desc_word: s.c_word.unwrap_or(c.desc_word),
            plan: s.c_plan.unwrap_or(c.plan),
            wait: s.c_wait.unwrap_or(c.wait),
            version: s.c_version.unwrap_or(c.version),
            vreset: s.c_vreset.unwrap_or(c.vreset),
            complete: s.c_complete.unwrap_or(c.complete),
            load: s.c_load.unwrap_or(c.load),
            store: s.c_store.unwrap_or(c.store),
            spawn: s.c_spawn.unwrap_or(c.spawn),
            resolve: s.c_resolve.unwrap_or(c.resolve),
        },
        scalar_rate: opt_rate(&s.scalar_rate)?.unwrap_or(d.scalar_rate),
        complete_rate: opt_rate(&s.complete_rate)?.unwrap_or(d.complete_rate),
        outbound_deps: s.outbound_deps.unwrap_or(d.outbound_deps),
        outbound_invokes: s.outbound_invokes.unwrap_or(d.outbound_invokes),
        inbound_invokes: s.inbound_invokes.unwrap_or(d.inbound_invokes),
        t_retry: s.t_retry.unwrap_or(d.t_retry),
        beat_bytes: beat_of(&s.beat_bytes, name)?,
        imem_bytes: opt_bytes(&s.imem_bytes, name, "imem_bytes")?.unwrap_or(d.imem_bytes),
        scratch_bytes: opt_bytes(&s.scratch_bytes, name, "scratch_bytes")?
            .unwrap_or(d.scratch_bytes),
        scalar: {
            let (x, c) = (s.scalar.as_ref(), d.scalar);
            let pick = |f: fn(&ScalarSec) -> Option<u64>, v| x.and_then(f).unwrap_or(v);
            super::ScalarCosts {
                alu: pick(|x| x.alu, c.alu),
                branch_taken: pick(|x| x.branch_taken, c.branch_taken),
                branch: pick(|x| x.branch, c.branch),
                load: pick(|x| x.load, c.load),
                store: pick(|x| x.store, c.store),
                mul: pick(|x| x.mul, c.mul),
                div: pick(|x| x.div, c.div),
            }
        },
        scratch_latency: s.scratch_latency.unwrap_or(d.scratch_latency),
        scratch_port_bytes: match opt_bytes(&s.scratch_port_bytes, name, "scratch_port_bytes")? {
            Some(0) => return err(format!("{name}.neutrino: scratch_port_bytes 0")),
            Some(b) => b,
            None => d.scratch_port_bytes,
        },
        idma_latency: s.idma_latency.unwrap_or(d.idma_latency),
        idma_bytes: match opt_bytes(&s.idma_bytes, name, "idma_bytes")? {
            Some(0) => return err(format!("{name}.neutrino: idma_bytes 0")),
            Some(b) => b,
            None => d.idma_bytes,
        },
    })
}

/// An optional byte count of the `neutrino` section of `name`.
fn opt_bytes(v: &Option<Num>, name: &str, key: &str) -> Result<Option<u64>, ConfigError> {
    v.as_ref()
        .map(|n| {
            n.bytes()
                .map_err(|e| ConfigError(format!("{name}.neutrino: {key}: {}", e.0)))
        })
        .transpose()
}
