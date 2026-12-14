//! A spawn whose arguments no program can read stops the run at the
//! spawn: the fixture literal.bin passes a struct literal, which the
//! compiler made a constant in the device's IMEM.

use std::path::Path;
use std::process::Command;

#[test]
fn a_spawn_of_a_struct_literal_stops_with_a_clear_error() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let out = Command::new(env!("CARGO_BIN_EXE_r2sim"))
        .args(["run", "--config"])
        .arg(root.join("../../configs/2p-smem.yaml"))
        .args(["--program", "rv", "--image"])
        .arg(root.join("../nu-rv/tests/fixtures/rv/literal.toml"))
        .output()
        .unwrap();
    assert!(!out.status.success());
    let text = String::from_utf8_lossy(&out.stdout) + String::from_utf8_lossy(&out.stderr);
    // The node, the pc of the spawn, the address in the device's IMEM, the
    // size from the cluster program's record, and the likely cause.
    assert!(
        text.contains(
            "root: pc 0x80: the spawn's arguments at 0x168 (8 bytes) are in no data scratch \
             or memory (a struct literal that the compiler made a constant in the IMEM? bind \
             it with `let`)"
        ),
        "{text}"
    );
}
