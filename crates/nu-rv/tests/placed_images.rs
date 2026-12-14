//! Several images in one IMEM, each linked at its own base: the images
//! placed there (`CoreMem::images`), and the program records found in
//! them.

mod common;

use common::two_p;
use nu_model::NeutrinoId;
use sim_core::ImemImage;

/// A program record (sim-core `abi::RECORD_BYTES`): entry, ABI version
/// 4, args 8, stack 4096, reserved 0, name, node type.
fn record(entry: u64, name: &str, node: &str) -> Vec<u8> {
    let mut r = Vec::new();
    r.extend(entry.to_le_bytes());
    for w in [4u32, 8, 4096, 0] {
        r.extend(w.to_le_bytes());
    }
    let mut text = |s: &str, n: usize| {
        let mut b = s.as_bytes().to_vec();
        b.resize(n, 0);
        r.extend(b);
    };
    text(name, 32);
    text(node, 16);
    r
}

fn image(base: u64, bytes: u64) -> ImemImage {
    ImemImage {
        base,
        bytes,
        file: None,
        node: None,
    }
}

#[test]
fn a_copy_replaces_the_images_it_overlaps() {
    let b = two_p();
    let core = b.sim.core(NeutrinoId(0));
    let mut mem = core.mem.borrow_mut();
    mem.place(image(0, 0x100));
    mem.place(image(0x200, 0x100));
    mem.place(image(0x400, 0x100));
    let bases = |m: &sim_core::CoreMem| m.images.iter().map(|i| i.base).collect::<Vec<_>>();
    assert_eq!(bases(&mem), [0, 0x200, 0x400]);
    // Over the end of the second and the start of the third.
    mem.place(image(0x2f0, 0x120));
    assert_eq!(bases(&mem), [0, 0x2f0]);
    // Adjacent images stay.
    mem.place(image(0x100, 0x100));
    assert_eq!(bases(&mem), [0, 0x100, 0x2f0]);
    assert_eq!(mem.image_at(0x1ff).map(|i| i.base), Some(0x100));
    assert_eq!(mem.image_at(0x410), None);
    // No bytes, no image.
    mem.place(image(0x800, 0));
    assert_eq!(bases(&mem), [0, 0x100, 0x2f0]);
}

#[test]
fn records_are_found_in_the_image_that_holds_the_entry() {
    let b = two_p();
    let core = b.sim.core(NeutrinoId(0));
    let mut mem = core.mem.borrow_mut();
    // Image A at 0 (its record at 0x40, entry 0x10) and image B at 0x1000
    // (its record at 0x1040, entry 0x1010).
    for (base, name) in [(0u64, "kind_a"), (0x1000, "kind_b")] {
        let r = record(base + 0x10, name, "root");
        let at = (base + 0x40) as usize;
        mem.imem()[at..at + r.len()].copy_from_slice(&r);
        mem.place(image(base, 0x200));
    }
    let names = |m: &mut sim_core::CoreMem, entry| {
        nu_rv::loaded_records(m, "root", entry)
            .into_iter()
            .map(|r| (r.name, r.at, r.entry))
            .collect::<Vec<_>>()
    };
    assert_eq!(
        names(&mut mem, None),
        [
            ("kind_a".to_string(), 0x40, 0x10),
            ("kind_b".to_string(), 0x1040, 0x1010)
        ]
    );
    assert_eq!(
        names(&mut mem, Some(0x1010)),
        [("kind_b".to_string(), 0x1040, 0x1010)]
    );
    assert_eq!(
        names(&mut mem, Some(0x10)),
        [("kind_a".to_string(), 0x40, 0x10)]
    );
    // An entry in no placed image finds none.
    assert!(names(&mut mem, Some(0x800)).is_empty());
    // A copy over part of image B: its record no longer counts, although
    // its bytes are still in the IMEM.
    mem.place(image(0x1100, 0x100));
    assert!(names(&mut mem, Some(0x1010)).is_empty());
    // A record whose entry is outside its image is not a record.
    assert!(nu_rv::records_at(&record(0x10, "x", "root"), 0x1000).is_empty());
}
