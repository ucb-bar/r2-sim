//! The key cap (2026-11-14): a task has at most `max_keys` keys in deps,
//! local and remote together (default 6); more is Invalid at its owner,
//! for a local and for a forwarded invoke. Config: tests/configs/two_sm.yaml.

use nu_model::{Dep, Range};
use sim_core::{build_config_file, Built, Descriptor, FatalError, NuCtx, ProfileRegistry};

fn two_sm(sets: &[&str]) -> Built {
    let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/configs/two_sm.yaml");
    build_config_file(&p, sets, ProfileRegistry::with_builtins()).expect("config")
}

/// A join on `n` keys of sm1's sync range, invoked by `by`, with its dst in
/// the sync range of `owner`: its fatal error, if any.
fn join_of(sets: &[&str], n: u64, by: &str, owner: &str) -> Option<FatalError> {
    let b = two_sm(sets);
    let s1 = b.sync_only(b.nu("root.gpc0.sm1")).unwrap().base;
    let dst = b.sync_only(b.nu(owner)).unwrap().base + 64 * 512;
    let keys: Vec<Dep> = (0..n).map(|i| Dep::Unversioned(s1 + i * 512)).collect();
    let d = Descriptor::join(Range::from_len(dst, 512), keys);
    let nu = b.nu(by);
    let mut sim = b.sim;
    sim.spawn(nu, move |ctx: NuCtx| async move {
        ctx.invoke(d).await;
    });
    sim.run().fatal.map(|f| f.error)
}

fn too_many(e: Option<FatalError>, n: u64, max: u64) {
    let want = format!("a task with {n} keys, above the cap of {max} (max_keys)");
    assert_eq!(e, Some(FatalError::Invalid(want)));
}

#[test]
fn six_keys_enter_and_seven_are_invalid() {
    assert_eq!(join_of(&[], 6, "root.gpc0.sm1", "root.gpc0.sm1"), None);
    too_many(join_of(&[], 7, "root.gpc0.sm1", "root.gpc0.sm1"), 7, 6);
}

#[test]
fn a_forwarded_invoke_counts_against_its_owners_cap() {
    // sm0 forwards a join into sm1's sync range: sm1's cap decides.
    too_many(join_of(&[], 7, "root.gpc0.sm0", "root.gpc0.sm1"), 7, 6);
    let sets = ["root.gpc0.sm1.neutrino.max_keys=8"];
    assert_eq!(join_of(&sets, 8, "root.gpc0.sm0", "root.gpc0.sm1"), None);
    // Remote keys count: sm0's own join on 7 keys of sm1 is invalid at sm0.
    too_many(join_of(&sets, 7, "root.gpc0.sm0", "root.gpc0.sm0"), 7, 6);
}

#[test]
fn the_cap_is_a_config_value() {
    let sets = ["root.gpc0.sm1.neutrino.max_keys=3"];
    assert_eq!(join_of(&sets, 3, "root.gpc0.sm1", "root.gpc0.sm1"), None);
    too_many(join_of(&sets, 4, "root.gpc0.sm1", "root.gpc0.sm1"), 4, 3);
}
