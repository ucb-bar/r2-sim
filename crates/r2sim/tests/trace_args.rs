//! The raw trace 1.13 and 1.14 (trace-raw.md): the argument area of each task of an
//! RV program (`descs`), the argument blocks of the Muon tasks and the
//! argument structs of the started programs (`blocks`), and the waits of
//! the RV programs (`waits`), with the manifest's `descriptor_abi`,
//! `desc_fields` and `kernels`. The fixtures run on configs/2p-smem.yaml.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::Value;

const NULL32: u32 = u32::MAX;
const NULL64: u64 = u64::MAX;
const FIXTURES: &str = "../nu-rv/tests/fixtures/rv";

fn dir(test: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("r2sim-trace-args-{}-{test}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// Runs the fixture `name` (its image file) with `args`, the stats into
/// `d/stats.json`; with `raw`, a raw dump into `d/raw`.
fn run(d: &Path, name: &str, raw: bool, args: &[&str]) {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let fx = root.join(FIXTURES);
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_r2sim"));
    cmd.args(["run", "--config"])
        .arg(root.join("../../configs/2p-smem.yaml"))
        .args(["--program", "rv", "--image"])
        .arg(fx.join(format!("{name}.toml")))
        .arg("--stats")
        .arg(d.join("stats.json"))
        .args(args);
    if raw {
        cmd.arg("--trace-raw").arg(d.join("raw"));
    }
    let out = cmd.output().unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

fn manifest(d: &Path) -> Value {
    serde_json::from_str(&std::fs::read_to_string(d.join("raw/manifest.json")).unwrap()).unwrap()
}

fn records(d: &Path, stem: &str, size: usize) -> Vec<Vec<u8>> {
    let b = std::fs::read(d.join(format!("raw/{stem}.bin"))).unwrap();
    assert_eq!(b.len() % size, 0, "{stem}");
    b.chunks(size).map(|c| c.to_vec()).collect()
}

fn u16_at(r: &[u8], o: usize) -> u16 {
    u16::from_le_bytes([r[o], r[o + 1]])
}

fn u32_at(r: &[u8], o: usize) -> u32 {
    u32::from_le_bytes(r[o..o + 4].try_into().unwrap())
}

fn u64_at(r: &[u8], o: usize) -> u64 {
    u64::from_le_bytes(r[o..o + 8].try_into().unwrap())
}

/// A task record's fields that the tests use.
struct Task {
    nu: u16,
    op: String,
    dst_base: u64,
    dst_len: u64,
    invoke: u64,
    complete: u64,
    flags: u32,
    pc: u32,
}

fn tasks(d: &Path, m: &Value) -> HashMap<u32, Task> {
    let ops = m["opcodes"].as_array().unwrap();
    records(d, "tasks", 120)
        .iter()
        .map(|t| {
            (
                u32_at(t, 0),
                Task {
                    nu: u16_at(t, 4),
                    op: ops[u16_at(t, 10) as usize].as_str().unwrap().into(),
                    dst_base: u64_at(t, 24),
                    dst_len: u64_at(t, 32),
                    invoke: u64_at(t, 48),
                    complete: u64_at(t, 72),
                    flags: u32_at(t, 104),
                    pc: u32_at(t, 112),
                },
            )
        })
        .collect()
}

/// A descs record: gid, opcode name, args_bytes, and the area's fields by
/// the manifest's `desc_fields` (the value of each, sign-extended for
/// kind `i`).
struct Desc {
    gid: u32,
    op: String,
    args_bytes: u16,
    area: Vec<u8>,
    fields: HashMap<String, i64>,
}

fn descs(d: &Path, m: &Value) -> Vec<Desc> {
    let ops = m["opcodes"].as_array().unwrap();
    records(d, "descs", 56)
        .iter()
        .map(|r| {
            let op = ops[u16_at(r, 4) as usize].as_str().unwrap().to_string();
            let n = u16_at(r, 6);
            let area = r[8..8 + (n as usize).min(48)].to_vec();
            let fields = m["desc_fields"][&op]
                .as_array()
                .unwrap()
                .iter()
                .map(|f| {
                    let (o, b) = (
                        f["offset"].as_u64().unwrap() as usize,
                        f["bytes"].as_u64().unwrap() as usize,
                    );
                    let mut w = [0u8; 8];
                    w[..b].copy_from_slice(&area[o..o + b]);
                    let mut v = i64::from_le_bytes(w);
                    if f["kind"] == "i" {
                        v = (v << (64 - 8 * b)) >> (64 - 8 * b);
                    }
                    (f["name"].as_str().unwrap().to_string(), v)
                })
                .collect();
            Desc {
                gid: u32_at(r, 0),
                op,
                args_bytes: n,
                area,
                fields,
            }
        })
        .collect()
}

/// A blocks record: gid, kind, bytes, kernel and the data (its first
/// `bytes`, at most 96).
struct Block {
    gid: u32,
    kind: u8,
    bytes: u16,
    kernel: u16,
    data: Vec<u8>,
}

fn blocks(d: &Path) -> Vec<Block> {
    records(d, "blocks", 108)
        .iter()
        .map(|r| {
            let n = u16_at(r, 6);
            assert_eq!((r[5], u16_at(r, 10)), (0, 0), "pad");
            assert!(r[12 + (n as usize).min(96)..].iter().all(|&b| b == 0));
            Block {
                gid: u32_at(r, 0),
                kind: r[4],
                bytes: n,
                kernel: u16_at(r, 8),
                data: r[12..12 + (n as usize).min(96)].to_vec(),
            }
        })
        .collect()
}

/// A waits record.
#[derive(Debug, PartialEq)]
struct Wait {
    start: u64,
    end: u64,
    base: u64,
    version: u32,
    producer: u32,
    pc: u32,
    nu: u16,
}

fn waits(d: &Path) -> Vec<Wait> {
    records(d, "waits", 48)
        .iter()
        .map(|r| {
            assert_eq!((u16_at(r, 42), u32_at(r, 44)), (0, 0), "pad");
            Wait {
                start: u64_at(r, 0),
                end: u64_at(r, 8),
                base: u64_at(r, 16),
                version: u32_at(r, 24),
                producer: u32_at(r, 28),
                pc: u32_at(r, 32),
                nu: u16_at(r, 40),
            }
        })
        .collect()
}

/// The stats of a run without the wall-clock entries.
fn stats(d: &Path) -> Value {
    let mut s: Value =
        serde_json::from_str(&std::fs::read_to_string(d.join("stats.json")).unwrap()).unwrap();
    for k in ["wall_seconds", "events_per_second"] {
        s.as_object_mut().unwrap().remove(k);
    }
    s
}

/// The common checks of a full dump: one descs record per task (all have a
/// pc), in gid order, with the task's opcode; one kind 0 block per Muon
/// task, its kernel and size those of the task's area; the files sorted.
fn common(d: &Path, m: &Value) -> (HashMap<u32, Task>, Vec<Desc>, Vec<Block>, Vec<Wait>) {
    let (t, ds, bs, ws) = (tasks(d, m), descs(d, m), blocks(d), waits(d));
    let mut gids: Vec<u32> = t.keys().copied().collect();
    gids.sort();
    assert_eq!(ds.iter().map(|x| x.gid).collect::<Vec<_>>(), gids);
    for x in &ds {
        assert_ne!(t[&x.gid].pc, NULL32);
        assert_eq!(t[&x.gid].op, x.op);
    }
    let muon: Vec<&Desc> = ds.iter().filter(|x| x.op == "muon.vector").collect();
    let kind0: Vec<&Block> = bs.iter().filter(|b| b.kind == 0).collect();
    assert_eq!(muon.len(), kind0.len());
    for (x, b) in muon.iter().zip(&kind0) {
        assert_eq!(x.gid, b.gid);
        assert_eq!(x.fields["kernel"], b.kernel as i64);
        assert_eq!(x.fields["args_bytes"], b.bytes as i64);
    }
    assert!(bs.windows(2).all(|w| w[0].gid < w[1].gid));
    assert!(ws
        .windows(2)
        .all(|w| (w[0].nu, w[0].start) <= (w[1].nu, w[1].start)));
    for w in &ws {
        assert!(w.end == NULL64 || w.start <= w.end);
        assert_ne!(w.pc, NULL32);
    }
    (t, ds, bs, ws)
}

#[test]
fn the_manifest_names_the_fields_of_each_opcode_and_the_kernels() {
    let d = dir("manifest");
    run(&d, "probe3", true, &[]);
    let m = manifest(&d);
    assert_eq!(m["version"], serde_json::json!([1, 14]));
    assert_eq!(m["descriptor_abi"], 4);
    // desc_fields: by the manifest's opcode names.
    let mut keys: Vec<&str> = m["desc_fields"]
        .as_object()
        .unwrap()
        .keys()
        .map(|k| k.as_str())
        .collect();
    keys.sort();
    let mut ops: Vec<&str> = m["opcodes"]
        .as_array()
        .unwrap()
        .iter()
        .map(|o| o.as_str().unwrap())
        .collect();
    ops.sort();
    assert_eq!(keys, ops);
    assert_eq!(m["desc_fields"]["join"], serde_json::json!([]));
    assert_eq!(
        m["desc_fields"]["muon.vector"],
        serde_json::json!([
            {"name": "kernel", "offset": 0, "bytes": 2, "kind": "kernel"},
            {"name": "args_bytes", "offset": 2, "bytes": 2, "kind": "u"},
            {"name": "args", "offset": 8, "bytes": 8, "kind": "addr"},
        ])
    );
    let flags = m["desc_fields"]["atlas.matmul"]
        .as_array()
        .unwrap()
        .iter()
        .find(|f| f["name"] == "flags")
        .unwrap();
    assert_eq!(
        flags["bits"],
        serde_json::json!({"ACCUMULATE": 0, "KEEP": 1, "TRANSPOSE_B": 2})
    );
    // kernels: the registry, flags by bit index.
    let ep = &m["kernels"][2];
    assert_eq!(
        (ep["id"].as_u64(), ep["name"].as_str()),
        (Some(2), Some("epilogue"))
    );
    assert_eq!(ep["bytes"], 80);
    assert_eq!(ep["flags"]["BIAS"], 1);
    let rows = ep["fields"]
        .as_array()
        .unwrap()
        .iter()
        .find(|f| f["name"] == "rows")
        .unwrap();
    assert_eq!(rows["type"], "u32");
    // The new record types: their layouts add up to the record sizes.
    let bytes = |t: &str| -> u64 {
        match t {
            "u8" => 1,
            "u16" => 2,
            "u32" => 4,
            "u64" => 8,
            t => t
                .strip_prefix("u8[")
                .and_then(|n| n.strip_suffix(']'))
                .unwrap()
                .parse()
                .unwrap(),
        }
    };
    for (stem, size) in [("descs", 56), ("blocks", 108), ("waits", 48)] {
        let sum: u64 = m["records"][stem]
            .as_array()
            .unwrap()
            .iter()
            .map(|f| bytes(f[1].as_str().unwrap()))
            .sum();
        assert_eq!(sum, size, "{stem}");
    }
    assert_eq!(
        m["records"]["descs"][3],
        serde_json::json!(["area", "u8[48]"])
    );
    assert_eq!(
        m["records"]["blocks"][6],
        serde_json::json!(["data", "u8[96]"])
    );
}

#[test]
fn the_tasks_of_probe3() {
    let d = dir("probe3");
    run(&d, "probe3", true, &[]);
    let m = manifest(&d);
    let (t, ds, bs, ws) = common(&d, &m);
    let (smem, dram) = (0x52_0000_0000_u64, 0x50_0000_0000_u64);
    const BYTES: u64 = 128 * 128 * 2;
    let ops: Vec<(&str, u16)> = ds.iter().map(|x| (x.op.as_str(), x.args_bytes)).collect();
    assert_eq!(
        ops,
        [
            ("dma", 32),
            ("atlas.matmul", 40),
            ("atlas.matmul", 40),
            ("muon.vector", 16),
            ("muon.vector", 16)
        ]
    );
    let f = |i: usize, name: &str| ds[i].fields[name];
    // The 2D copy: 128 rows of 144 B at a pitch of 256 B.
    assert_eq!(
        [
            "src",
            "dst",
            "row_bytes",
            "rows",
            "src_stride",
            "dst_stride"
        ]
        .map(|n| f(0, n)),
        [dram as i64, smem as i64, 144, 128, 256, 144]
    );
    // The split matmul (a2, b2 the offset of bank 1) and the transposed one.
    assert_eq!(
        ["a", "b", "a2", "b2", "k", "flags"].map(|n| f(1, n)),
        [
            smem as i64,
            (smem + BYTES) as i64,
            0x8_0000,
            0x8_0000,
            64,
            0
        ]
    );
    assert_eq!(
        ["a2", "b2", "m", "n", "k", "flags"].map(|n| f(2, n)),
        [0, 0, 128, 128, 72, 1 << 2]
    );
    // The Muon tasks: the epilogue (kernel 2, 80 B) and the opaque task.
    assert_eq!(["kernel", "args_bytes"].map(|n| f(3, n)), [2, 80]);
    assert_eq!(["kernel", "args_bytes"].map(|n| f(4, n)), [0, 24]);
    // The area: the bytes after the descriptor's header and keys (the
    // vector's 4 reserved bytes are 0).
    assert_eq!(&ds[3].area[4..8], &[0; 4]);
    // Their blocks: the epilogue's c, out, bias, rows and flags (BIAS) at
    // the registry's offsets; the opaque task's src, ops and bytes_in.
    assert_eq!(bs.len(), 2);
    let field = |k: &Value, name: &str| -> usize {
        k["fields"]
            .as_array()
            .unwrap()
            .iter()
            .find(|f| f["name"] == name)
            .unwrap()["offset"]
            .as_u64()
            .unwrap() as usize
    };
    let (ep, op) = (&m["kernels"][2], &m["kernels"][0]);
    let e = &bs[0].data;
    assert_eq!((bs[0].gid, bs[0].kernel, e.len()), (3, 2, 80));
    assert_eq!(u64_at(e, field(ep, "c")), smem + 2 * BYTES);
    assert_eq!(u64_at(e, field(ep, "out")), smem + 3 * BYTES);
    assert_eq!(u64_at(e, field(ep, "bias")), dram + 0x10_0000);
    assert_eq!(u32_at(e, field(ep, "rows")), 128);
    assert_eq!(
        u32_at(e, field(ep, "flags")),
        1 << ep["flags"]["BIAS"].as_u64().unwrap()
    );
    let o = &bs[1].data;
    assert_eq!((bs[1].gid, bs[1].kernel, o.len()), (4, 0, 24));
    assert_eq!(u64_at(o, field(op, "src")), smem + 3 * BYTES);
    assert_eq!(u32_at(o, field(op, "ops")), 128 * 128);
    assert_eq!(u32_at(o, field(op, "bytes_in")), BYTES as u32);
    // The wait for version 2 of out: its producer is the opaque task, and
    // it ends after that task completes.
    assert_eq!(ws.len(), 1);
    let w = &ws[0];
    assert_eq!(
        (w.nu, w.base, w.version, w.producer),
        (0, smem + 3 * BYTES, 2, 4)
    );
    assert!(w.start < t[&4].complete && t[&4].complete <= w.end);
}

#[test]
fn the_three_level_spawns_and_waits() {
    let d = dir("three");
    run(&d, "three-level", true, &["--functional", "builtin"]);
    let m = manifest(&d);
    let (t, ds, bs, ws) = common(&d, &m);
    // One kind 1 block per spawn: the 4-byte argument struct, k = 256.
    let spawns: Vec<u32> = ds
        .iter()
        .filter(|x| x.op == "spawn")
        .map(|x| x.gid)
        .collect();
    let kind1: Vec<&Block> = bs.iter().filter(|b| b.kind == 1).collect();
    assert_eq!(kind1.iter().map(|b| b.gid).collect::<Vec<_>>(), spawns);
    assert_eq!(spawns.len(), 10);
    for b in &kind1 {
        assert_eq!((b.bytes, b.kernel), (4, u16::MAX));
        assert_eq!(b.data, 256u32.to_le_bytes());
    }
    // A spawn's area: its child, entry 0x2a, and the struct's address.
    for x in ds.iter().filter(|x| x.op == "spawn") {
        assert_eq!(x.fields["entry"], 0x2a);
    }
    // The waits: the device and each cluster wait for each spawn's done
    // (unversioned), each SM for version 1 of its C. The producer is the
    // spawn or the matmul whose dst holds the key, on the same Neutrino as
    // the wait (a spawn's done range is its invoker's), and the wait ends
    // after it completes.
    assert_eq!(ws.len(), 18);
    for w in &ws {
        let p = &t[&w.producer];
        assert!(p.dst_base <= w.base && w.base < p.dst_base + p.dst_len.max(1));
        assert!(p.complete <= w.end);
        match p.op.as_str() {
            "spawn" => assert_eq!(w.version, NULL32),
            "atlas.matmul" => assert_eq!((w.version, p.nu), (1, w.nu)),
            op => panic!("producer {op}"),
        }
    }
}

#[test]
fn a_fence_waits_for_the_open_untracked_tasks() {
    let d = dir("fence");
    run(&d, "fence", true, &[]);
    let m = manifest(&d);
    let (t, _, bs, ws) = common(&d, &m);
    // The cluster's argument struct: bytes = 16384.
    assert_eq!(bs.len(), 1);
    assert_eq!((bs[0].kind, bs[0].bytes), (1, 8));
    assert_eq!(bs[0].data, 16384u64.to_le_bytes());
    // The two untracked copies (task flags bit 0) of the cluster.
    let copies: Vec<(&u32, &Task)> = t.iter().filter(|(_, x)| x.op == "dma").collect();
    assert_eq!(copies.len(), 2);
    assert!(copies.iter().all(|(_, x)| x.flags & 1 != 0 && x.nu == 1));
    let (last, lt) = copies.iter().max_by_key(|(_, x)| x.complete).unwrap();
    // The device's wait, then the cluster's two fences: the first starts
    // with both copies open and ends when the last completes; the second
    // has none open.
    assert_eq!(ws.len(), 3);
    assert_eq!((ws[0].nu, ws[0].version), (0, NULL32));
    let (f1, f2) = (&ws[1], &ws[2]);
    assert_eq!((f1.nu, f1.base, f1.version), (1, 0, NULL32));
    assert!(copies
        .iter()
        .all(|(_, x)| x.invoke <= f1.start && f1.start < x.complete));
    assert_eq!((f1.producer, f1.end), (**last, lt.complete));
    assert_eq!((f2.nu, f2.base, f2.producer), (1, 0, NULL32));
    assert!(f1.end <= f2.start && f2.start <= f2.end);
}

#[test]
fn a_window_keeps_the_records_of_its_tasks_and_waits() {
    let d = dir("window");
    run(
        &d,
        "three-level",
        true,
        &["--functional", "builtin", "--set", "trace.window=[0, 300]"],
    );
    let m = manifest(&d);
    let t = tasks(&d, &m);
    let ds = descs(&d, &m);
    let mut gids: Vec<u32> = t.keys().copied().collect();
    gids.sort();
    // The device's first IMEM copies and spawns: invoked before 300.
    assert_eq!(gids, [0, 1, 2, 3]);
    assert_eq!(ds.iter().map(|x| x.gid).collect::<Vec<_>>(), gids);
    // The argument structs of spawns 1 and 3, whose programs start after
    // the window.
    let bs = blocks(&d);
    assert_eq!(
        bs.iter().map(|b| (b.gid, b.kind)).collect::<Vec<_>>(),
        [(1, 1), (3, 1)]
    );
    // The device's first wait (for the done of spawn 1) starts in the
    // window; the clusters' and SMs' waits start after it.
    let ws = waits(&d);
    assert_eq!(ws.len(), 1);
    assert_eq!((ws[0].nu, ws[0].producer), (0, 1));
    assert!(ws[0].start < 300);
}

#[test]
fn the_record_filter_drops_the_new_files() {
    let d = dir("filter");
    run(&d, "probe3", true, &["--set", "trace.records=[tasks]"]);
    for stem in ["descs", "blocks", "waits", "spawn_args"] {
        assert!(!d.join(format!("raw/{stem}.bin")).exists(), "{stem}");
    }
}

#[test]
fn the_new_files_exist_when_empty() {
    // A root program that exits at once (`nu.exit` at its entry, offset
    // 4; its record at 0x700): the three files are empty.
    let d = dir("empty");
    let mut image = vec![0u8; 0x748];
    image[4..8].copy_from_slice(&0x500bu32.to_le_bytes());
    let r = 0x700;
    image[r..r + 8].copy_from_slice(&4u64.to_le_bytes());
    image[r + 8..r + 12].copy_from_slice(&4u32.to_le_bytes());
    image[r + 24..r + 29].copy_from_slice(b"empty");
    image[r + 56..r + 60].copy_from_slice(b"root");
    std::fs::write(d.join("empty.bin"), &image).unwrap();
    std::fs::write(
        d.join("empty.toml"),
        "[[entry]]\nimem = \"root\"\nbin = \"empty.bin\"\n",
    )
    .unwrap();
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let out = Command::new(env!("CARGO_BIN_EXE_r2sim"))
        .args(["run", "--config"])
        .arg(root.join("../../configs/2p-smem.yaml"))
        .args(["--program", "rv", "--image"])
        .arg(d.join("empty.toml"))
        .arg("--trace-raw")
        .arg(d.join("raw"))
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    for stem in ["descs", "blocks", "waits", "spawn_args"] {
        assert_eq!(
            std::fs::metadata(d.join(format!("raw/{stem}.bin")))
                .unwrap()
                .len(),
            0
        );
    }
}

#[test]
fn the_trace_does_not_change_the_run() {
    for (name, args) in [
        ("probe3", &[][..]),
        ("three-level", &["--functional", "builtin"][..]),
        ("fence", &[][..]),
    ] {
        let (a, b) = (
            dir(&format!("{name}-plain")),
            dir(&format!("{name}-traced")),
        );
        run(&a, name, false, args);
        run(&b, name, true, args);
        assert_eq!(stats(&a), stats(&b), "{name}");
    }
}

/// The `spawn_args` records (1.14): (gid, the whole argument struct); each
/// record is zero-padded to a multiple of 8 bytes.
fn spawn_args(d: &Path) -> Vec<(u32, Vec<u8>)> {
    let b = std::fs::read(d.join("raw/spawn_args.bin")).unwrap();
    let (mut out, mut at) = (Vec::new(), 0);
    while at < b.len() {
        let (gid, n) = (u32_at(&b, at), u32_at(&b, at + 4) as usize);
        let end = at + 8 + n;
        out.push((gid, b[at + 8..end].to_vec()));
        let next = (8 + n).next_multiple_of(8) + at;
        assert!(b[end..next].iter().all(|&x| x == 0), "padding");
        at = next;
    }
    assert_eq!(at, b.len());
    out
}

#[test]
fn spawn_args_hold_the_whole_struct_of_each_started_program() {
    let d = dir("spawn-args");
    run(&d, "three-level", true, &["--functional", "builtin"]);
    let m = manifest(&d);
    assert_eq!(
        m["records"]["spawn_args"],
        serde_json::json!([["gid", "u32"], ["bytes", "u32"], ["data", "u8[bytes]"]])
    );
    // One record per spawn, in gid order, as the kind 1 blocks.
    let args = spawn_args(&d);
    let kind1: Vec<(u32, Vec<u8>)> = blocks(&d)
        .into_iter()
        .filter(|b| b.kind == 1)
        .map(|b| (b.gid, b.data))
        .collect();
    assert_eq!(args, kind1);
    assert_eq!(args.len(), 10);
    // The fence fixture: its 8-byte struct, bytes = 16384.
    let d = dir("spawn-args-fence");
    run(&d, "fence", true, &[]);
    let args = spawn_args(&d);
    assert_eq!(args.len(), 1);
    assert_eq!(args[0].1, 16384u64.to_le_bytes());
}

/// The summary of a dump.
fn summary(d: &Path) -> Value {
    serde_json::from_str(&std::fs::read_to_string(d.join("raw/summary.json")).unwrap()).unwrap()
}

#[test]
fn a_normal_run_ended_finished() {
    let d = dir("ended");
    run(&d, "probe3", true, &[]);
    let s = summary(&d);
    assert_eq!(s["ended"], "finished");
    assert!(s.get("panic").is_none());
    assert!(s["end_time"].as_u64().unwrap() > 0);
}

#[test]
fn a_panicking_run_writes_its_open_records_and_ended_panic() {
    // R2SIM_TEST_PANIC_AT: r2sim panics at the first task completion at or
    // after cycle 1000 of three-level (the device's and the clusters'
    // programs are open, the SM matmuls complete from about 1500).
    let d = dir("panic");
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let out = Command::new(env!("CARGO_BIN_EXE_r2sim"))
        .args(["run", "--config"])
        .arg(root.join("../../configs/2p-smem.yaml"))
        .args(["--program", "rv", "--functional", "builtin", "--image"])
        .arg(root.join(FIXTURES).join("three-level.toml"))
        .arg("--trace-raw")
        .arg(d.join("raw"))
        .env("R2SIM_TEST_PANIC_AT", "1000")
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("R2SIM_TEST_PANIC_AT"));
    let s = summary(&d);
    assert_eq!(s["ended"], "panic");
    assert!(s["panic"].as_str().unwrap().contains("R2SIM_TEST_PANIC_AT"));
    assert_eq!(
        (s["events"].is_null(), s["wall_seconds"].is_null()),
        (true, true)
    );
    let end = s["end_time"].as_u64().unwrap();
    assert!(end >= 1000);
    // Every task, the open ones with null retire; all 11 programs, the
    // device's without a return; the waits still open have a null end.
    let m = manifest(&d);
    let t = tasks(&d, &m);
    assert_eq!(t.len(), 28);
    let retire_null = records(&d, "tasks", 120)
        .iter()
        .filter(|r| u64_at(r, 80) == NULL64)
        .count();
    assert!(retire_null > 0);
    let progs = records(&d, "programs", 32);
    assert_eq!(progs.len(), 11);
    let device: Vec<&Vec<u8>> = progs.iter().filter(|p| u16_at(p, 0) == 0).collect();
    assert_eq!(device.len(), 1);
    assert_eq!(u64_at(device[0], 24), NULL64, "the device program's end");
    let ws = waits(&d);
    assert!(ws.iter().any(|w| w.end == NULL64 && w.nu == 0));
    assert_eq!(s["counts"]["tasks"], 28);
    assert_eq!(s["counts"]["waits"].as_u64().unwrap() as usize, ws.len());
    // The manifest has the images and call paths of the final write.
    assert!(m["images"].as_array().is_some_and(|i| !i.is_empty()));
}
