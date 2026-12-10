//! Artifact bytes against runtime emission, the manifest round trip, and every rejection.
//! Pure: no driver, toolkit or `cuda` feature.
use super::{Artifact, GENERATOR_VERSION, Mismatch};
use crate::cuda::fused::options::FusedOptions;
use crate::cuda::fused::ptx::{self, Count, FusedNode, FusedOp, FusedSpec, Operand};
use crate::cuda::fused::schedule::{modules, schedules};

/// A manifest-body rewrite of the structural tamper cases.
type Edit = dyn Fn(&str) -> String;

pub(crate) const HEADLINE: [FusedNode; 2] = [
    FusedNode {
        op: FusedOp::Add,
        left: Operand::Input(0),
        right: Operand::Input(1),
    },
    FusedNode {
        op: FusedOp::Mul,
        left: Operand::Previous,
        right: Operand::Input(2),
    },
];
const MUL_ADD: [FusedNode; 2] = [
    FusedNode {
        op: FusedOp::Mul,
        left: Operand::Input(0),
        right: Operand::Input(1),
    },
    FusedNode {
        op: FusedOp::Add,
        left: Operand::Previous,
        right: Operand::Input(2),
    },
];

/// `artifact` with `from` replaced by `to` in module `index`'s text; its checksum is valid
/// again once the pair is serialized.
pub(crate) fn with_module_text(
    mut artifact: Artifact,
    index: usize,
    (from, to): (&str, &str),
) -> Artifact {
    let module = &mut artifact.modules[index];
    assert!(module.ptx.contains(from));
    module.ptx = module.ptx.replace(from, to);
    artifact
}

fn headline(options: FusedOptions, count: Count) -> Artifact {
    Artifact::build(&HEADLINE, options, count).unwrap()
}

fn rejected(manifest: &str, ptx: &[u8]) -> String {
    Artifact::parse(manifest, ptx)
        .expect_err("the artifact must be rejected")
        .message()
        .to_owned()
}

fn geometries(options: FusedOptions) -> Vec<(u32, u32)> {
    schedules((options.block(), options.width()), options.candidates())
}

#[test]
fn artifact_bytes_are_byte_for_byte_the_runtime_emission_of_the_same_specs() {
    let cases = [
        (FusedOptions::new(), Count::Runtime),
        (FusedOptions::new().with_candidates(false), Count::Runtime),
        (
            FusedOptions::new().with_block(512).with_width(8),
            Count::Runtime,
        ),
        (FusedOptions::new(), Count::Exact(777)),
        (
            FusedOptions::new().with_width(1).with_candidates(false),
            Count::Exact(4096),
        ),
    ];

    let mut compared = 0;
    for (options, count) in cases {
        for nodes in [&HEADLINE, &MUL_ADD] {
            let artifact = Artifact::build(nodes, options, count).unwrap();
            let wanted = modules(&geometries(options));
            assert_eq!(artifact.modules().len(), wanted.len());

            for (module, (block, widths)) in artifact.modules().iter().zip(&wanted) {
                assert_eq!(
                    (module.block(), module.widths()),
                    (*block, widths.as_slice())
                );

                let spec = FusedSpec::try_new(nodes, (*block, widths), count).unwrap();
                assert_eq!(module.ptx().as_bytes(), ptx::emit(&spec).as_bytes());
                compared += 1;
            }

            assert!(artifact.check((nodes, count), &geometries(options)).is_ok());
            assert_eq!(
                Artifact::parse(&artifact.manifest(), &artifact.ptx_bytes()).unwrap(),
                artifact
            );
        }
    }

    // Default options publish 8 schedules over blocks 256/512/128: 3 modules; singles 1.
    assert_eq!(compared, 2 * (3 + 1 + 3 + 3 + 1));
}

#[test]
fn building_is_deterministic_and_the_manifest_round_trips_with_its_checksum() {
    let artifact = headline(FusedOptions::new(), Count::Runtime);
    let again = headline(FusedOptions::new(), Count::Runtime);

    assert_eq!(artifact.manifest(), again.manifest());
    assert_eq!(artifact.ptx_bytes(), again.ptx_bytes());

    let (manifest, ptx) = (artifact.manifest(), artifact.ptx_bytes());
    assert!(manifest.starts_with("train-station-fused-artifact 1\n"));
    assert!(
        manifest.contains("count runtime\nnode add in0 in1\nnode mul prev in2\nmodule block=256 ")
    );
    assert!(manifest.ends_with(&format!("checksum {:032x}\n", artifact.checksum())));

    let parsed = Artifact::parse(&manifest, &ptx).unwrap();
    assert_eq!(parsed, artifact);
    assert_eq!(parsed.generator(), GENERATOR_VERSION);

    let exact = headline(
        FusedOptions::new().with_candidates(false),
        Count::Exact(777),
    );
    assert!(exact.manifest().contains("count exact 777\n"));
    assert_eq!(
        Artifact::parse(&exact.manifest(), &exact.ptx_bytes()).unwrap(),
        exact
    );

    // Distinct inputs have distinct checksums.
    assert_ne!(artifact.checksum(), exact.checksum());
}

#[test]
fn fnv1a_128_matches_the_published_empty_and_single_byte_vectors() {
    // Offset basis for the empty input; 'a' from the FNV reference vectors.
    assert_eq!(
        super::text::fnv1a_128(&[]),
        0x6c62_272e_07bb_0142_62b8_2175_6295_c58d
    );
    assert_eq!(
        super::text::fnv1a_128(&[b"a"]),
        0xd228_cb69_6f1a_8caf_7891_2b70_4e4a_8964
    );
}

#[test]
fn tampered_truncated_and_malformed_artifacts_are_rejected_with_specific_reasons() {
    let artifact = headline(FusedOptions::new().with_candidates(false), Count::Runtime);
    let (manifest, ptx) = (artifact.manifest(), artifact.ptx_bytes());

    // A flipped PTX byte (still text) and a flipped manifest byte.
    let mut flipped = ptx.clone();
    let at = flipped.iter().position(|byte| *byte == b'a').unwrap();
    flipped[at] = b'b';
    assert!(rejected(&manifest, &flipped).contains("checksum mismatch"));
    assert!(
        rejected(&manifest.replacen("node mul", "node add", 1), &ptx).contains("checksum mismatch")
    );

    // A wrong checksum value.
    let sum = format!("{:032x}", artifact.checksum());
    let wrong = format!("{:032x}", artifact.checksum() ^ 1);
    assert!(rejected(&manifest.replace(&sum, &wrong), &ptx).contains("checksum mismatch"));

    // Truncation anywhere.
    assert!(rejected(&manifest[..manifest.len() - 7], &ptx).contains("checksum line"));
    let before_checksum = &manifest[..manifest.rfind("checksum ").unwrap()];
    assert!(rejected(before_checksum, &ptx).contains("no checksum line"));
    assert!(rejected(&manifest, &ptx[..ptx.len() - 1]).contains("PTX is"));
    let mut longer = ptx.clone();
    longer.push(b'\n');
    assert!(rejected(&manifest, &longer).contains("PTX is"));
    assert!(rejected("", &[]).contains("no checksum line"));

    // Structure.
    let reseal = |edit: &dyn Fn(&str) -> String| {
        let body = edit(&manifest[..manifest.rfind("checksum ").unwrap()]);
        let sum = super::text::fnv1a_128(&[body.as_bytes(), &ptx]);
        format!("{body}checksum {sum:032x}\n")
    };

    let cases: [(&Edit, &str); 6] = [
        (
            &|text| text.replacen("artifact 1", "artifact 2", 1),
            "format is unsupported",
        ),
        (
            &|text| text.replacen("node add in0 in1", "node sub in0 in1", 1),
            "outside add/mul",
        ),
        (
            &|text| text.replacen("in1", "in9", 1),
            "reads at most four operands",
        ),
        (
            &|text| text.replacen("numerics strict\n", "", 1),
            "`numerics`",
        ),
        (
            &|text| text.replacen("widths=1,4", "widths=4,1", 1),
            "ascend",
        ),
        (&|text| format!("{text}stray line\n"), "unrecognized line"),
    ];

    for (edit, reason) in cases {
        let text = reseal(edit);
        let message = rejected(&text, &ptx);
        assert!(message.contains(reason), "{reason}: {message}");
    }
}

#[test]
fn module_text_that_disagrees_with_the_manifest_or_the_loader_is_rejected() {
    let artifact = headline(FusedOptions::new().with_candidates(false), Count::Runtime);

    // Another .target in the text only: the checksum is valid, the header disagrees.
    let mut retargeted = artifact.clone();
    retargeted.modules[0].ptx = retargeted.modules[0]
        .ptx
        .replace(".target sm_75", ".target sm_90");
    let message = rejected(&retargeted.manifest(), &retargeted.ptx_bytes());
    assert!(message.contains("header disagrees"), "{message}");

    // An interior nul can never be loaded.
    let mut nul = artifact.clone();
    nul.modules[0].ptx.push('\0');
    assert!(rejected(&nul.manifest(), &nul.ptx_bytes()).contains("nul"));

    // Non-UTF-8 bytes under a valid checksum.
    let mut raw = artifact.ptx_bytes();
    raw[40] = 0xff;
    let body = {
        let manifest = artifact.manifest();
        manifest[..manifest.rfind("checksum ").unwrap()].to_owned()
    };
    let sum = super::text::fnv1a_128(&[body.as_bytes(), &raw]);
    assert!(rejected(&format!("{body}checksum {sum:032x}\n"), &raw).contains("UTF-8"));

    // A block twice, and a block the emitter cannot produce.
    let mut twice = artifact.clone();
    twice.modules = vec![twice.modules[0].clone(), twice.modules[0].clone()].into();
    assert!(rejected(&twice.manifest(), &twice.ptx_bytes()).contains("block twice"));
    let mut odd = artifact.clone();
    odd.modules[0].block = 100;
    assert!(rejected(&odd.manifest(), &odd.ptx_bytes()).contains("multiple of 32"));
}

#[test]
fn safe_import_rejects_checksum_valid_changes_to_every_executable_obligation() {
    let edits = [
        ("add.rn.f32", "mul.rn.f32"),
        ("mul.rn.f32", "add.rn.f32"),
        ("add.rn.f32", "add.rz.f32"),
        ("[fused_v1_in0]", "[fused_v1_in1]"),
        ("setp.ge.u64", "setp.gt.u64"),
        ("st.global", "// st.global"),
        ("0xffc00000", "0x7fc00000"),
        ("ret;", "ret;\n// extra body"),
    ];

    for count in [Count::Runtime, Count::Exact(777)] {
        let artifact = headline(FusedOptions::new().with_width(8), count);
        for index in 0..artifact.modules().len() {
            for edit in edits {
                let changed = with_module_text(artifact.clone(), index, edit);
                let message = rejected(&changed.manifest(), &changed.ptx_bytes());
                assert!(message.contains("body differs"), "{edit:?}: {message}");
            }
        }
    }
}

#[test]
fn safe_import_rejects_a_canonical_body_under_a_different_declaration() {
    let artifact = headline(FusedOptions::new(), Count::Exact(777));
    let mut changed = artifact.clone();
    changed.nodes = MUL_ADD.into();
    assert!(rejected(&changed.manifest(), &changed.ptx_bytes()).contains("body differs"));

    changed = artifact.clone();
    changed.count = Count::Exact(778);
    assert!(rejected(&changed.manifest(), &changed.ptx_bytes()).contains("body differs"));

    changed = artifact.clone();
    changed.modules[0].block = 1024;
    assert!(rejected(&changed.manifest(), &changed.ptx_bytes()).contains("body differs"));

    changed = artifact;
    changed.modules[0].widths = Box::from([1]);
    assert!(rejected(&changed.manifest(), &changed.ptx_bytes()).contains("body differs"));
}

#[test]
fn safe_import_rejects_resealed_module_boundary_changes_and_trailing_text() {
    let artifact = headline(FusedOptions::new(), Count::Runtime);

    for delta in [-1, 1] {
        let mut changed = artifact.clone();

        if delta < 0 {
            let byte = changed.modules[0].ptx.pop().unwrap();
            changed.modules[1].ptx.insert(0, byte);
        } else {
            let byte = changed.modules[1].ptx.remove(0);
            changed.modules[0].ptx.push(byte);
        }

        // The PTX file is identical, but the resealed manifest changes its partition.
        assert_eq!(changed.ptx_bytes(), artifact.ptx_bytes());
        assert!(rejected(&changed.manifest(), &changed.ptx_bytes()).contains("body differs"));
    }

    let mut changed = artifact;
    changed
        .modules
        .last_mut()
        .unwrap()
        .ptx
        .push_str("// trailing text\n");
    assert!(rejected(&changed.manifest(), &changed.ptx_bytes()).contains("body differs"));
}

#[test]
fn safe_import_rejects_unsupported_emitter_target_numerics_and_dtype() {
    let artifact = headline(FusedOptions::new(), Count::Runtime);
    let mut changed = artifact.clone();
    changed.generator = "another-emitter".to_owned();
    assert!(
        rejected(&changed.manifest(), &changed.ptx_bytes()).contains(Mismatch::Generator.reason())
    );

    changed = artifact.clone();
    changed.target = "sm_90".to_owned();
    assert!(
        rejected(&changed.manifest(), &changed.ptx_bytes()).contains(Mismatch::Target.reason())
    );

    changed = artifact.clone();
    changed.isa = (9, 0);
    assert!(
        rejected(&changed.manifest(), &changed.ptx_bytes()).contains(Mismatch::Target.reason())
    );

    changed = artifact.clone();
    changed.numerics = "fast".to_owned();
    assert!(
        rejected(&changed.manifest(), &changed.ptx_bytes()).contains(Mismatch::Numerics.reason())
    );

    changed = artifact;
    changed.dtype = "f64".to_owned();
    assert!(rejected(&changed.manifest(), &changed.ptx_bytes()).contains(Mismatch::Dtype.reason()));
}

#[test]
fn the_manifest_is_checked_against_the_request_with_a_specific_mismatch() {
    let options = FusedOptions::new();
    let geometry = geometries(options);
    let artifact = headline(options, Count::Runtime);

    assert_eq!(
        artifact.check((&HEADLINE, Count::Runtime), &geometry),
        Ok(())
    );
    assert_eq!(
        artifact.check((&MUL_ADD, Count::Runtime), &geometry),
        Err(Mismatch::Chain)
    );
    assert_eq!(
        artifact.check((&HEADLINE[..1], Count::Runtime), &geometry),
        Err(Mismatch::Chain)
    );
    assert_eq!(
        artifact.check((&HEADLINE, Count::Exact(777)), &geometry),
        Err(Mismatch::Count)
    );

    let exact = headline(options, Count::Exact(777));
    assert_eq!(
        exact.check((&HEADLINE, Count::Exact(778)), &geometry),
        Err(Mismatch::Count)
    );
    assert_eq!(
        exact.check((&HEADLINE, Count::Runtime), &geometry),
        Err(Mismatch::Count)
    );

    // A request whose schedules need a block or width set the artifact lacks.
    let single = headline(options.with_candidates(false), Count::Runtime);
    assert_eq!(
        single.check((&HEADLINE, Count::Runtime), &geometry),
        Err(Mismatch::Modules)
    );

    let narrow = geometries(options.with_width(8).with_candidates(false));
    assert_eq!(
        single.check((&HEADLINE, Count::Runtime), &narrow),
        Err(Mismatch::Modules)
    );

    for (edit, wanted) in [
        (
            (&|artifact: &mut Artifact| artifact.generator = "0.9.0".to_owned())
                as &dyn Fn(&mut Artifact),
            Mismatch::Generator,
        ),
        (
            &|artifact| artifact.target = "sm_90".to_owned(),
            Mismatch::Target,
        ),
        (&|artifact| artifact.isa = (9, 0), Mismatch::Target),
        (
            &|artifact| artifact.numerics = "fast".to_owned(),
            Mismatch::Numerics,
        ),
        (
            &|artifact| artifact.dtype = "f64".to_owned(),
            Mismatch::Dtype,
        ),
    ] {
        let mut changed = artifact.clone();
        edit(&mut changed);

        assert_eq!(
            changed.check((&HEADLINE, Count::Runtime), &geometry),
            Err(wanted)
        );
        assert!(!wanted.reason().is_empty());
    }
}
