//! A parser of port trace files (format 1): the header comes first, each
//! line has the fields of its event, ids and cycles are decimal (or `-1`),
//! addresses, versions and masks hexadecimal, and the cycles do not go
//! back.

/// What a trace file holds.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Summary {
    /// The core's id, from `cfg core`.
    pub core: u32,
    /// Input and observation lines.
    pub inputs: usize,
    pub observations: usize,
    /// Lines per event name.
    pub events: std::collections::BTreeMap<String, usize>,
}

/// One field kind.
#[derive(Clone, Copy)]
enum F {
    /// Decimal, or `-1`.
    Id,
    /// Hexadecimal.
    Hex,
    /// A key: owner (id), address, version (hex).
    Key,
    /// A descriptor after its gid.
    Desc,
    /// A word (a table or stall name).
    Word,
}

use F::*;

fn fields(event: &str) -> Option<&'static [F]> {
    Some(match event {
        "INV" => &[Id, Desc],
        "WAIT" => &[Key],
        "FENCE" | "VRA" | "RET" => &[],
        "VER" => &[Hex, Hex],
        "VRS" => &[Id, Hex],
        "EPOCH" => &[Id],
        "MINV" => &[Id, Id, Desc],
        "MVRS" => &[Id, Hex],
        "MAWAIT" => &[Id, Id, Hex, Hex],
        "MACK" => &[Id, Id, Id, Key],
        "MRSV" | "RETRY" => &[Id, Id, Key],
        "MSTART" => &[Id, Id, Id],
        "MRET" | "ISSUE" | "CMP" => &[Id],
        _ => return None,
    })
}

fn observation(event: &str) -> Option<&'static [F]> {
    Some(match event {
        "ENTER" => &[Id, Hex],
        "STALL" => &[Word],
        "REFUSE" => &[Id, Word],
        "READY" | "RETIRE" => &[Id],
        "WAITDONE" => &[],
        "AWAIT" => &[Id, Id, Hex, Hex],
        "ACK" => &[Id, Id, Id],
        "RSV" | "INVOUT" | "RETOUT" => &[Id, Id],
        "VRSOUT" => &[Id, Hex],
        "START" => &[Id, Id, Id],
        _ => return None,
    })
}

fn id(s: &str) -> Result<i64, String> {
    match s.parse::<i64>() {
        Ok(v) if v >= -1 => Ok(v),
        _ => Err(format!("{s:?} is not an id")),
    }
}

fn hex(s: &str, bits: u32) -> Result<u64, String> {
    let v = u64::from_str_radix(s, 16).map_err(|_| format!("{s:?} is not hexadecimal"))?;
    if bits < 64 && v >> bits != 0 {
        return Err(format!("{s} has more than {bits} bits"));
    }
    Ok(v)
}

/// Reads the fields `kinds` from `it`.
fn take<'a>(it: &mut impl Iterator<Item = &'a str>, kinds: &[F]) -> Result<(), String> {
    let mut next = || it.next().ok_or("too few fields".to_string());
    for k in kinds {
        match k {
            Id => {
                id(next()?)?;
            }
            Hex => {
                hex(next()?, 64)?;
            }
            Word => {
                next()?;
            }
            Key => {
                id(next()?)?;
                hex(next()?, 32)?;
                hex(next()?, 32)?;
            }
            Desc => {
                // dst_owner dst_addr dst_len mask flags pe kind child ndeps keys
                id(next()?)?;
                hex(next()?, 32)?;
                hex(next()?, 32)?;
                hex(next()?, 32)?;
                let flags = id(next()?)?;
                if !(0..=3).contains(&flags) {
                    return Err(format!("flags {flags}"));
                }
                id(next()?)?;
                let kind = id(next()?)?;
                if !(0..=3).contains(&kind) {
                    return Err(format!("kind {kind}"));
                }
                id(next()?)?;
                let n = id(next()?)?;
                for _ in 0..n.max(0) {
                    take(&mut *it, &[Key])?;
                }
                return Ok(());
            }
        }
    }
    Ok(())
}

/// Parses the text of one trace file.
pub fn parse(text: &str) -> Result<Summary, String> {
    let mut s = Summary::default();
    let (mut header, mut seen_core, mut last) = (true, false, 0u64);
    for (n, line) in text.lines().enumerate() {
        let err = |e: String| format!("line {}: {e}: {line:?}", n + 1);
        if line.starts_with('#') || line.is_empty() {
            continue;
        }
        let mut it = line.split(' ');
        let first = it.next().unwrap_or("");
        if first == "cfg" {
            if !header {
                return Err(err("a cfg line after an event".into()));
            }
            if it.next() == Some("core") {
                s.core = it
                    .next()
                    .and_then(|v| v.parse().ok())
                    .ok_or_else(|| err("core id".into()))?;
                seen_core = true;
            }
            continue;
        }
        if !seen_core {
            return Err(err("an event before `cfg core`".into()));
        }
        header = false;
        let cycle: u64 = first.parse().map_err(|_| err("cycle".into()))?;
        if cycle < last {
            return Err(err(format!("cycle {cycle} after {last}")));
        }
        last = cycle;
        let mut name = it.next().ok_or_else(|| err("no event".into()))?;
        let kinds = if name == "=" {
            name = it.next().ok_or_else(|| err("no observation".into()))?;
            s.observations += 1;
            observation(name)
        } else {
            s.inputs += 1;
            fields(name)
        }
        .ok_or_else(|| err(format!("unknown event {name}")))?;
        take(&mut it, kinds).map_err(err)?;
        if let Some(extra) = it.next() {
            return Err(err(format!("extra field {extra:?}")));
        }
        *s.events.entry(name.to_string()).or_default() += 1;
    }
    if !seen_core {
        return Err("no `cfg core` line".into());
    }
    Ok(s)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_example_of_the_format_parses() {
        let t = "cfg core 3 root.gpc0.sm1 sm
cfg granule 128
cfg tables scoreboard 128 execution 256 pending 4 versions 256 inbound_refs 4 outbound_deps 32 inbound_invokes 4 outbound_invokes 4
cfg headroom 6
cfg pes 6
cfg own 88800000 400
cfg own 88a00000 20000
cfg flow readyvalid
120 MSTART 1 0 77
121 INV 812 3 88800000 4 ffffffff 1 4 0 -1 1 0 1000000 1
121 = ENTER 812 1
121 = AWAIT 0 0 1000000 1
230 MACK 0 1 812 0 1000000 1
1180 MRSV 0 812 0 1000000 1
1180 = READY 812
1190 ISSUE 812
1904 CMP 812
1904 = RETIRE 812
";
        let s = parse(t).unwrap();
        assert_eq!((s.core, s.inputs, s.observations), (3, 6, 4));
    }

    #[test]
    fn bad_lines_are_errors() {
        let head = "cfg core 0 root root\n";
        for (bad, why) in [
            ("5 INV 1 0 10 1 ffffffff 1 0 0 -1 1 0 10", "too few fields"),
            ("5 WAIT 0 x 1", "not hexadecimal"),
            ("5 NOPE", "unknown event"),
            ("5 CMP 1 2", "extra field"),
            ("5 = READY", "too few fields"),
            ("5 WAIT 0 100000000 1", "more than 32 bits"),
        ] {
            let e = parse(&format!("{head}{bad}\n")).unwrap_err();
            assert!(e.contains(why), "{bad}: {e}");
        }
        let e = parse(&format!("{head}9 CMP 1\n8 CMP 2\n")).unwrap_err();
        assert!(e.contains("cycle 8 after 9"), "{e}");
        let e = parse(&format!("{head}9 CMP 1\ncfg granule 128\n")).unwrap_err();
        assert!(e.contains("after an event"), "{e}");
    }
}
