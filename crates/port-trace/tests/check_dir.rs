//! Checks a written trace directory by the format (ignored by default):
//!
//!     PORT_TRACE_DIR=DIR cargo test -p port-trace --test check_dir -- --ignored --nocapture
//!
//! Every core file of run.json parses; the event counts of all cores are
//! printed, and no task is left without a gid (`-1` in a gid field). With
//! `PORT_TRACE_REPLAY=1` each core is also replayed into nu-model
//! ([`port_trace::replay::check`]).

use port_trace::check;

#[test]
#[ignore]
fn a_trace_directory_parses() {
    let dir = std::path::PathBuf::from(std::env::var("PORT_TRACE_DIR").expect("PORT_TRACE_DIR"));
    let run: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("run.json")).unwrap()).unwrap();
    let cores = run["cores"].as_array().unwrap();
    let mut total = std::collections::BTreeMap::<String, usize>::new();
    let (mut inputs, mut obs, mut unnamed) = (0, 0, 0);
    for c in cores {
        let id = c["id"].as_u64().unwrap();
        let text = std::fs::read_to_string(dir.join(format!("core-{id}.trace"))).unwrap();
        let s = check::parse(&text).unwrap_or_else(|e| panic!("core {id}: {e}"));
        if std::env::var_os("PORT_TRACE_REPLAY").is_some() {
            port_trace::replay::check(&text).unwrap_or_else(|e| panic!("core {id}: {e}"));
        }
        assert_eq!(s.core as u64, id);
        inputs += s.inputs;
        obs += s.observations;
        for (k, v) in s.events {
            *total.entry(k).or_default() += v;
        }
        unnamed += text
            .lines()
            .filter(|l| {
                let f: Vec<&str> = l.split(' ').collect();
                matches!(f.get(1), Some(&"INV") | Some(&"MINV"))
                    && f.get(if f[1] == "INV" { 2 } else { 3 }) == Some(&"-1")
            })
            .count();
    }
    println!(
        "{} cores, {inputs} inputs, {obs} observations; tasks without a gid: {unnamed}",
        cores.len()
    );
    println!("{total:?}");
    assert_eq!(unnamed, 0);
}
