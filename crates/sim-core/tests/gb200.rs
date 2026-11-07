//! The GB200-like configuration (configs/gb200.yaml): two dies in a flat
//! tree. It builds; one hash spreads the L2 and the HBM over both dies'
//! slices and channels, with the die from address bits 21 and 15; a read
//! from the other die crosses NV-HBI and costs its latency both ways; die
//! 1's GPCs reach the root Neutrino over the die-to-die control link.

use nu_model::{Addr, AddressHash, Range};
use sim_core::{build_config_file, Args, Built, Descriptor, NuCtx, ProfileRegistry, Stats};

fn gb200() -> Built {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../configs/gb200.yaml");
    build_config_file::<&str>(&path, &[], ProfileRegistry::with_builtins())
        .unwrap_or_else(|e| panic!("gb200.yaml: {e}"))
}

/// The hash whose physical range holds memory `name`'s blocks.
fn hash_of(b: &Built, name: &str) -> AddressHash {
    let phys = b.memory(name);
    b.sim
        .hashes()
        .find(|h| h.to_range.covers(&phys))
        .unwrap()
        .clone()
}

#[test]
fn the_gb200_configuration_builds_with_two_dies() {
    let b = gb200();
    let sim = &b.sim;
    // The root, 8 GPCs and 148 SMs (four GPCs of 19, 19, 18, 18 per die).
    assert_eq!(sim.topology().len(), 1 + 8 + 148);
    let count = |p: &str| {
        sim.memories()
            .iter()
            .filter(|m| m.name.starts_with(p))
            .count()
    };
    for p in ["root.l2.b", "root.l2_1.b", "root.hbm.b", "root.hbm_1.b"] {
        assert_eq!(count(p), 128, "{p}");
    }
    // Two hash links, each over both dies: 8 index masks (7 slice bits and
    // the die).
    let hashes: Vec<_> = sim.hashes().collect();
    assert_eq!(hashes.len(), 2);
    for h in &hashes {
        assert_eq!(h.index.len(), 8);
        assert_eq!(h.index[7], (1 << 21) | (1 << 15), "the die bit");
    }
    assert_eq!(
        b.memory("root.l2").len() + b.memory("root.l2_1").len(),
        126 << 20
    );
    assert_eq!(
        b.memory("root.hbm").len() + b.memory("root.hbm_1").len(),
        186 << 30
    );
}

#[test]
fn the_die_of_an_address_is_bit_21_xor_bit_15() {
    let b = gb200();
    for (mem, die1) in [("root.l2", "root.l2_1"), ("root.hbm", "root.hbm_1")] {
        let h = hash_of(&b, mem);
        let (d0, d1) = (b.memory(mem), b.memory(die1));
        let die = |a: u64| {
            let p = h.rewrite(a);
            if d0.contains(Addr(p)) {
                0
            } else {
                assert!(d1.contains(Addr(p)));
                1
            }
        };
        let base = h.range.base;
        assert_eq!(base & ((1 << 21) | (1 << 15)), 0);
        assert_eq!(
            [
                die(base),
                die(base + 0x8000),
                die(base + 0x20_0000),
                die(base + 0x20_8000)
            ],
            [0, 1, 1, 0],
            "{mem}"
        );
    }
}

/// One read of 128 B by SM (g, 0) from the L2's linear address `src`.
fn read(g: u32, src: u64) -> Stats {
    let b = gb200();
    let sm = format!("root.gpc{g}.sm0");
    let smem = b.memory(&format!("{sm}.smem")).base;
    let d = Descriptor {
        opcode: b.sim.profiles().lookup("dma").unwrap(),
        pe: Some(b.pe(&format!("{sm}.dma"))),
        dst: Range::from_len(smem, 512),
        versioned: true,
        untracked: false,
        dst_mask: nu_model::FULL_MASK,
        inferred_version: None,
        pc: None,
        call_path: Vec::new(),
        bytes: Vec::new(),
        deps: vec![],
        label: None,
        args: Args::Dma {
            src: Addr(src),
            dst: Addr(smem),
            bytes: 128,
            rows: None,
        },
    };
    let nu = b.nu(&sm);
    let mut sim = b.sim;
    sim.set_timeline(true);
    sim.spawn(nu, move |ctx: NuCtx| async move {
        let h = ctx.invoke(d).await;
        ctx.wait(h.addr, h.version).await;
    });
    let s = sim.run();
    assert_eq!(s.fatal, None);
    s
}

fn link_bytes(s: &Stats, dir: &str) -> u64 {
    s.resources
        .iter()
        .find(|r| r.name == format!("root.d0_sbus_to_d1_sbus.{dir}"))
        .unwrap()
        .bytes
}

#[test]
fn a_read_from_the_other_die_crosses_nv_hbi_both_ways() {
    let base = hash_of(&gb200(), "root.l2").range.base;
    let (on_d0, on_d1) = (base, base + 0x8000);
    let time = |s: &Stats| s.tasks[0].complete.unwrap() - s.tasks[0].issue.unwrap();
    // A die-0 SM (gpc0) and a die-1 SM (gpc4): the near L2 hit costs 364
    // cycles (the [DIE] figure the slice latency is set from), the far one
    // 360 more (NV-HBI's 180 each way), and only the far read's data crosses
    // the link (die 1 to die 0 is the link's b-to-a direction).
    let (near0, far0) = (read(0, on_d0), read(0, on_d1));
    let (near1, far1) = (read(4, on_d1), read(4, on_d0));
    assert_eq!((time(&near0), time(&far0)), (364, 724));
    assert_eq!((time(&near1), time(&far1)), (364, 724));
    assert_eq!(
        (link_bytes(&near0, "ba"), link_bytes(&far0, "ba")),
        (0, 128)
    );
    assert_eq!(
        (link_bytes(&near1, "ab"), link_bytes(&far1, "ab")),
        (0, 128)
    );
}

#[test]
fn die_1_gpcs_reach_the_root_neutrino_over_the_die_to_die_control_link() {
    let b = gb200();
    let topo = b.sim.topology();
    let root = b.nu("root");
    // gpc0's control link (40) to die 0's control crossbar, where the root
    // Neutrino is; gpc4's to die 1's, then the die-to-die control link (180).
    assert_eq!(topo.path(b.nu("root.gpc0"), root).latency, 40);
    assert_eq!(topo.path(b.nu("root.gpc4"), root).latency, 40 + 180);
}
