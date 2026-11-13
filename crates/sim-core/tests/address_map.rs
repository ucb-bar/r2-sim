//! The address map: the root's span (`root_bits`) with the other nodes'
//! spaces above it, the checks of overlap and of the key width (a key
//! holds 32 bits of granule address), on the configurations of configs/.

use nu_model::{NeutrinoId, Range};
use sim_core::{abi, build_config_file, Built, ConfigError, ProfileRegistry};

fn config(name: &str, sets: &[&str]) -> Result<Built, ConfigError> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../configs")
        .join(name);
    build_config_file(&path, sets, ProfileRegistry::with_builtins())
}

fn spaces(b: &Built) -> Vec<(String, Range)> {
    (0..b.sim.topology().len())
        .map(|i| {
            let nu = NeutrinoId(i as u32);
            (b.sim.topology().path_name(nu), b.own_space(nu))
        })
        .collect()
}

#[test]
fn the_rtx6000_map_has_39_bits() {
    // The root: [0, 2^38), the DRAM in it. gpc g: 2^38 | (g + 1) << 34;
    // its SM s: that | (s + 1) << 29; 2^29 bytes each.
    let b = config("rtx6000.yaml", &[]).unwrap();
    assert_eq!(b.own_space(b.nu("root")), Range::new(0, 1 << 38));
    assert_eq!(
        b.own_space(b.nu("root.gpc0")),
        Range::from_len(1 << 38 | 1 << 34, 1 << 29)
    );
    assert_eq!(
        b.own_space(b.nu("root.gpc11.sm15")),
        Range::from_len(1 << 38 | 12 << 34 | 16 << 29, 1 << 29)
    );
    assert!(b.own_space(b.nu("root")).covers(&b.memory("root.hbm")));
    assert_eq!(
        (
            abi::addr_bits(&b),
            abi::granule_shift(&b),
            abi::key_addr_bits(&b)
        ),
        (39, 7, 32)
    );
    assert_eq!(abi::node_base(&b), 1 << 38);
    let s = spaces(&b);
    for (i, (p, r)) in s.iter().enumerate() {
        if i > 0 {
            assert!(r.base >= 1 << 38 && r.bound <= 1 << 39, "{p}: {r}");
        }
        for (q, o) in &s[i + 1..] {
            assert!(!r.overlaps(o), "{p} {r} and {q} {o}");
        }
    }
}

#[test]
fn every_configuration_fits_a_key() {
    for (name, bits) in [
        ("rtx6000.yaml", 39),
        ("rtx6000-half.yaml", 39),
        ("gb200.yaml", 40),
        ("2p.yaml", 39),
        ("2p-smem.yaml", 39),
    ] {
        let b = config(name, &[]).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(abi::addr_bits(&b), bits, "{name}");
        assert!(abi::addr_bits(&b) - abi::granule_shift(&b) <= abi::KEY_ADDR_BITS);
    }
}

#[test]
fn node_spaces_that_overlap_the_root_are_an_error() {
    // Fields 4 + 5 and offset_bits 29: 38 bits, above root_bits 37.
    let e = config("rtx6000.yaml", &["global.address.root_bits=37"])
        .err()
        .unwrap();
    assert!(e.0.contains("overlap the root's: root_bits 37"), "{e}");
}

#[test]
fn addresses_wider_than_a_key_are_an_error() {
    // root_bits 39: 40-bit addresses, 33 bits of 128-byte granules.
    let e = config("rtx6000.yaml", &["global.address.root_bits=39"])
        .err()
        .unwrap();
    assert!(e.0.contains("need 33 bits in a key, which has 32"), "{e}");
    // root_bits 63: 64-bit addresses.
    let e = config(
        "rtx6000.yaml",
        &[
            "global.address.root_bits=63",
            "global.address.offset_bits=38",
        ],
    )
    .err()
    .unwrap();
    assert!(e.0.contains("need 57 bits in a key"), "{e}");
}
