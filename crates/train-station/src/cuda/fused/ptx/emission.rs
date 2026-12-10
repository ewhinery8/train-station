//! Text of one PTX entry: the register file, the guarded loads and stores and the node chain,
//! emitted in the order that numbers the virtual registers.
use std::fmt::Write;

use crate::cuda::fused::ptx::{Count, FusedOp, FusedSpec, Operand, entry_name, width_slot};

/// Register file of one entry; every value gets a fresh virtual register.
#[derive(Default)]
struct Body {
    text: String,
    float: u32,
    bits: u32,
    wide: u32,
    pred: u32,
}

impl Body {
    fn line(&mut self, line: std::fmt::Arguments<'_>) {
        self.text.push_str("    ");
        // Writing to a String cannot fail.
        let _ = self.text.write_fmt(line);
        self.text.push('\n');
    }

    fn float(&mut self) -> String {
        self.float += 1;
        format!("%f{}", self.float - 1)
    }

    fn bits(&mut self) -> String {
        self.bits += 1;
        format!("%r{}", self.bits - 1)
    }

    fn wide(&mut self) -> String {
        self.wide += 1;
        format!("%rd{}", self.wide - 1)
    }

    fn pred(&mut self) -> String {
        self.pred += 1;
        format!("%p{}", self.pred - 1)
    }

    /// One strict node and its ordered-NaN repair: `selp` chain with the first operand last
    /// so it wins, over the canonical NaN, over the rounded result.
    fn node(&mut self, (op, canonical): (FusedOp, &str), (left, right): (&str, &str)) -> String {
        let name = match op {
            FusedOp::Add => "add",
            FusedOp::Mul => "mul",
        };

        let result = self.float();
        self.line(format_args!("{name}.rn.f32 {result}, {left}, {right};"));

        let [a_nan, b_nan, r_nan] = [(); 3].map(|()| self.pred());
        for (nan, value) in [(&a_nan, left), (&b_nan, right), (&r_nan, result.as_str())] {
            self.line(format_args!("testp.notanumber.f32 {nan}, {value};"));
        }

        let [a_bits, b_bits, r_bits, a_quiet, b_quiet] = [(); 5].map(|()| self.bits());
        for (bits, value) in [
            (&a_bits, left),
            (&b_bits, right),
            (&r_bits, result.as_str()),
        ] {
            self.line(format_args!("mov.b32 {bits}, {value};"));
        }

        self.line(format_args!("or.b32 {a_quiet}, {a_bits}, 0x00400000;"));
        self.line(format_args!("or.b32 {b_quiet}, {b_bits}, 0x00400000;"));

        let [t1, t2, t3] = [(); 3].map(|()| self.bits());
        self.line(format_args!(
            "selp.b32 {t1}, {canonical}, {r_bits}, {r_nan};"
        ));
        self.line(format_args!("selp.b32 {t2}, {b_quiet}, {t1}, {b_nan};"));
        self.line(format_args!("selp.b32 {t3}, {a_quiet}, {t2}, {a_nan};"));

        let repaired = self.float();
        self.line(format_args!("mov.b32 {repaired}, {t3};"));
        repaired
    }
}

/// Lanes per memory instruction, distinct from the elements owned by a thread.
#[inline]
pub(super) const fn access_lanes(width: u32) -> usize {
    match width {
        1 => 1,
        2 => 2,
        4 | 8 => 4,
        _ => unreachable!(),
    }
}

/// Vector load or store of `lanes` registers at `address`, predicated when `guard` is set.
fn access(
    body: &mut Body,
    (store, guard): (bool, Option<&str>),
    (address, lanes): (&str, &[String]),
) {
    let (head, cache) = if store { ("st", "") } else { ("ld", ".nc") };
    let guard = guard.map_or(String::new(), |guard| format!("@{guard} "));
    let count = access_lanes(lanes.len() as u32);

    let kind = match count {
        1 => "",
        2 => ".v2",
        4 => ".v4",
        _ => unreachable!(),
    };

    for (part, registers) in lanes.chunks_exact(count).enumerate() {
        let operand = if count == 1 {
            registers[0].clone()
        } else {
            format!("{{{}}}", registers.join(", "))
        };
        let at = format!("[{address}+{}]", part * count * 4);

        if store {
            body.line(format_args!(
                "{guard}{head}.global{kind}.f32 {at}, {operand};"
            ));
        } else {
            body.line(format_args!(
                "{guard}{head}.global{cache}{kind}.f32 {operand}, {at};"
            ));
        }
    }
}

/// What one entry emits: its function name, vector width and which guard paths the count
/// needs (`exit` when some thread may start past the count, `partial` when one thread may
/// straddle it).
struct Entry<'a> {
    spec: &'a FusedSpec,
    name: &'static str,
    width: u32,
    exit: bool,
    partial: bool,
}

/// The count register and the predicates that keep a thread inside the element count; the
/// predicates are empty unless the entry has a partial thread.
struct Guards {
    count: String,
    full: String,
    not_full: String,
}

/// How a partial thread keeps its loads and stores inside the count: one predicate for the
/// vector access and one per lane for the scalar repair. Both are empty for a full thread.
#[derive(Clone, Copy)]
struct Predication<'a> {
    guard: Option<&'a str>,
    lanes: &'a [String],
}

/// Register holding the canonical NaN every node repair selects.
fn canonical_nan(body: &mut Body) -> String {
    let canonical = body.bits();
    body.line(format_args!("mov.b32 {canonical}, 0xffc00000;"));
    canonical
}

impl<'a> Entry<'a> {
    fn new(spec: &'a FusedSpec, width: u32) -> Self {
        let divides = |unit: u64| matches!(spec.count, Count::Exact(count) if count % unit == 0);

        Self {
            spec,
            name: entry_name(width_slot(width).unwrap_or(0)),
            width,
            exit: !divides(u64::from(spec.block) * u64::from(width)),
            partial: width > 1 && !divides(u64::from(width)),
        }
    }

    fn lanes(&self) -> usize {
        self.width as usize
    }

    /// Global base addresses of the operands, then of the output.
    fn operand_bases(&self, body: &mut Body) -> Vec<String> {
        let name = self.name;
        let mut bases = Vec::new();

        for slot in (0..self.spec.inputs()).map(Some).chain([None]) {
            let (generic, global) = (body.wide(), body.wide());
            let label = slot.map_or("out".to_owned(), |input| format!("in{input}"));
            body.line(format_args!("ld.param.u64 {generic}, [{name}_{label}];"));
            body.line(format_args!("cvta.to.global.u64 {global}, {generic};"));
            bases.push(global);
        }

        bases
    }

    /// Index of the thread's first element: `global thread id * width`.
    fn first_element(&self, body: &mut Body) -> String {
        let width = self.width;
        let (tid, cta, ntid, tid64, gid) = (
            body.bits(),
            body.bits(),
            body.bits(),
            body.wide(),
            body.wide(),
        );

        body.line(format_args!("mov.u32 {tid}, %tid.x;"));
        body.line(format_args!("mov.u32 {cta}, %ctaid.x;"));
        body.line(format_args!("mov.u32 {ntid}, %ntid.x;"));
        body.line(format_args!("cvt.u64.u32 {tid64}, {tid};"));
        body.line(format_args!("mad.wide.u32 {gid}, {cta}, {ntid}, {tid64};"));

        let first = body.wide();
        body.line(format_args!("mul.lo.u64 {first}, {gid}, {width};"));
        first
    }

    /// The count, the exit test of threads past it and the full-vector predicates.
    fn guards(&self, body: &mut Body, first: &str) -> Guards {
        let (name, width) = (self.name, self.width);
        let count = body.wide();

        if self.exit || self.partial {
            match self.spec.count {
                Count::Runtime => body.line(format_args!("ld.param.u64 {count}, [{name}_count];")),
                Count::Exact(exact) => body.line(format_args!("mov.u64 {count}, {exact};")),
            }
        }

        if self.exit {
            let past = body.pred();
            body.line(format_args!("setp.ge.u64 {past}, {first}, {count};"));
            body.line(format_args!("@{past} bra $done;"));
        }

        let (full, not_full) = if self.partial {
            (body.pred(), body.pred())
        } else {
            Default::default()
        };

        if self.partial {
            let end = body.wide();
            body.line(format_args!("add.u64 {end}, {first}, {width};"));
            body.line(format_args!("setp.le.u64 {full}, {end}, {count};"));
            body.line(format_args!("not.pred {not_full}, {full};"));
        }

        Guards {
            count,
            full,
            not_full,
        }
    }

    /// Address of the thread's first element in every base (operands, then output).
    fn addresses(&self, body: &mut Body, (bases, first): (&[String], &str)) -> Vec<String> {
        let offset = body.wide();
        body.line(format_args!("shl.b64 {offset}, {first}, 2;"));

        bases
            .iter()
            .map(|base| {
                let address = body.wide();
                body.line(format_args!("add.u64 {address}, {base}, {offset};"));
                address
            })
            .collect()
    }

    /// Per-lane predicates of the partial thread only.
    fn lane_guards(&self, body: &mut Body, (first, guards): (&str, &Guards)) -> Vec<String> {
        if !self.partial {
            return Vec::new();
        }

        let (count, not_full) = (&guards.count, &guards.not_full);
        (0..self.lanes())
            .map(|lane| {
                let (index, guard) = (body.wide(), body.pred());
                body.line(format_args!("add.u64 {index}, {first}, {lane};"));
                body.line(format_args!(
                    "setp.lt.and.u64 {guard}, {index}, {count}, {not_full};"
                ));
                guard
            })
            .collect()
    }

    /// Registers of every operand, loaded once; a partial thread zero-fills them first and
    /// loads its in-range lanes one by one.
    fn loads(
        &self,
        body: &mut Body,
        (addresses, predication): (&[String], Predication<'_>),
    ) -> Vec<Vec<String>> {
        let mut values: Vec<Vec<String>> = Vec::new();

        for address in &addresses[..self.spec.inputs()] {
            let registers: Vec<String> = (0..self.lanes()).map(|_| body.float()).collect();

            if self.partial {
                for register in &registers {
                    body.line(format_args!("mov.f32 {register}, 0f00000000;"));
                }
            }

            access(body, (false, predication.guard), (address, &registers));
            for (lane, lane_guard) in predication.lanes.iter().enumerate() {
                body.line(format_args!(
                    "@{lane_guard} ld.global.nc.f32 {}, [{address}+{}];",
                    registers[lane],
                    lane * 4
                ));
            }

            values.push(registers);
        }

        values
    }

    /// The whole chain once per lane; returns each lane's result register.
    fn chain(&self, body: &mut Body, (values, canonical): (&[Vec<String>], &str)) -> Vec<String> {
        (0..self.lanes())
            .map(|lane| {
                let mut previous = String::new();

                for node in self.spec.nodes() {
                    let pick = |operand: Operand| match operand {
                        Operand::Input(input) => values[usize::from(input)][lane].clone(),
                        Operand::Previous => previous.clone(),
                    };
                    let (left, right) = (pick(node.left), pick(node.right));
                    previous = body.node((node.op, canonical), (&left, &right));
                }

                previous
            })
            .collect()
    }

    /// One store of the results at `output`, then the partial thread's per-lane stores.
    fn stores(
        &self,
        body: &mut Body,
        (output, results, predication): (&str, &[String], Predication<'_>),
    ) {
        access(body, (true, predication.guard), (output, results));
        for (lane, lane_guard) in predication.lanes.iter().enumerate() {
            body.line(format_args!(
                "@{lane_guard} st.global.f32 [{output}+{}], {};",
                lane * 4,
                results[lane]
            ));
        }
    }

    /// The entry text: signature, register declarations, the body and the exit label.
    fn finish(&self, body: Body) -> String {
        let name = self.name;
        let mut text = format!(".visible .entry {name}(\n");

        let parameters: Vec<String> = (0..self.spec.inputs())
            .map(|input| format!("    .param .u64 {name}_in{input}"))
            .chain([
                format!("    .param .u64 {name}_out"),
                format!("    .param .u64 {name}_count"),
            ])
            .collect();

        text.push_str(&parameters.join(",\n"));
        let _ = write!(text, "\n)\n.maxntid {}, 1, 1\n{{\n", self.spec.block);

        for (kind, used, prefix) in [
            (".pred", body.pred, "%p"),
            (".f32", body.float, "%f"),
            (".b32", body.bits, "%r"),
            (".b64", body.wide, "%rd"),
        ] {
            if used > 0 {
                let _ = writeln!(text, "    .reg {kind} {prefix}<{used}>;");
            }
        }

        text.push_str(&body.text);
        if self.exit {
            text.push_str("$done:\n");
        }
        text.push_str("    ret;\n}\n");

        text
    }
}

/// The text of the entry for vector `width` of `spec`.
pub(super) fn entry(spec: &FusedSpec, width: u32) -> String {
    let shape = Entry::new(spec, width);
    let mut body = Body::default();

    let canonical = canonical_nan(&mut body);
    let bases = shape.operand_bases(&mut body);
    let first = shape.first_element(&mut body);
    let guards = shape.guards(&mut body, &first);
    let addresses = shape.addresses(&mut body, (&bases, &first));
    let lane_guards = shape.lane_guards(&mut body, (&first, &guards));
    let predication = Predication {
        guard: shape.partial.then_some(guards.full.as_str()),
        lanes: &lane_guards,
    };

    let values = shape.loads(&mut body, (&addresses, predication));
    let results = shape.chain(&mut body, (&values, &canonical));
    let output = &addresses[spec.inputs()];
    shape.stores(&mut body, (output, &results, predication));

    shape.finish(body)
}
