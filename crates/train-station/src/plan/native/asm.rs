//! Instruction encoding of the native emitter: a small assembler for the handful of x86-64
//! instructions the add-multiply loops need, with labels and relative fixups. It builds a byte
//! image in memory; the executable mapping is made elsewhere.
use crate::TensorError;

/// General-purpose registers used by the emitted code.
const RAX: u8 = 0;
const RCX: u8 = 1;
const RDX: u8 = 2;
const RSI: u8 = 6;
const RDI: u8 = 7;
const R8: u8 = 8;

/// Labels of the emitted loops and the lane-number constant.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
enum Label {
    Wide,
    Single,
    Tail,
    Done,
    Scalar,
    Lanes,
}

/// A scaled-index or instruction-relative memory operand. Element size is four bytes.
#[derive(Clone, Copy)]
enum Memory {
    /// `[base + index * 4 + displacement]`; both registers below r8.
    Indexed {
        base: u8,
        index: u8,
        displacement: i32,
    },
    /// `[rip + label]`.
    Relative(Label),
}

/// The register or memory operand of the ModRM byte.
#[derive(Clone, Copy)]
enum Operand {
    Register(u8),
    Memory(Memory),
}

/// Writable code image, labels and the pending relative fixups. Bounded and finite.
#[derive(Default)]
pub(super) struct Assembler {
    bytes: Vec<u8>,
    bound: [Option<usize>; 6],
    fixups: Vec<(usize, Label)>,
}

/// Image size bound: one page of code and constants, the unit of the mapping.
pub(super) const IMAGE_LIMIT: usize = 4096;

/// Operation field of `83 /ext ib`.
const ADD: u8 = 0;
const SUB: u8 = 5;
const CMP: u8 = 7;

/// A VEX-encoded instruction: opcode map, implied prefix, vector length and opcode.
#[derive(Clone, Copy)]
struct Vex {
    map: u8,
    prefix: u8,
    wide: bool,
    opcode: u8,
}

impl Vex {
    /// 256-bit, map 0F, no implied prefix (`vmovups`, `vaddps`, `vmulps`).
    const fn wide(opcode: u8) -> Self {
        Self {
            map: 1,
            prefix: 0,
            wide: true,
            opcode,
        }
    }

    /// 256-bit, map 0F, implied 66 prefix (`vpcmpgtd`).
    const fn wide_66(opcode: u8) -> Self {
        Self {
            map: 1,
            prefix: 1,
            wide: true,
            opcode,
        }
    }

    /// 128-bit, map 0F, implied 66 prefix (`vmovd`).
    const fn narrow_66(opcode: u8) -> Self {
        Self {
            map: 1,
            prefix: 1,
            wide: false,
            opcode,
        }
    }

    /// 256-bit, map 0F38, implied 66 prefix (`vmaskmovps`, `vpbroadcastd`).
    const fn masked(opcode: u8) -> Self {
        Self {
            map: 2,
            prefix: 1,
            wide: true,
            opcode,
        }
    }
}

/// A legacy SSE instruction: optional mandatory prefix and the second opcode byte.
#[derive(Clone, Copy)]
struct Sse {
    prefix: Option<u8>,
    opcode: u8,
}

impl Sse {
    /// Packed single (`movups`, `addps`, `mulps`).
    const fn packed(opcode: u8) -> Self {
        Self {
            prefix: None,
            opcode,
        }
    }

    /// Scalar single (`movss`, `addss`, `mulss`).
    const fn scalar(opcode: u8) -> Self {
        Self {
            prefix: Some(0xF3),
            opcode,
        }
    }
}

impl Assembler {
    fn byte(&mut self, value: u8) {
        self.bytes.push(value);
    }

    fn bind(&mut self, label: Label) {
        self.bound[label as usize] = Some(self.bytes.len());
    }

    /// ModRM (and SIB, displacement) for `reg` and the operand.
    fn operand(&mut self, reg: u8, operand: Operand) {
        let field = (reg & 7) << 3;

        match operand {
            Operand::Register(register) => self.byte(0xC0 | field | (register & 7)),
            Operand::Memory(Memory::Indexed {
                base,
                index,
                displacement,
            }) => {
                debug_assert!(base < 8 && index < 8 && base != 5);

                // Scale 4 in the SIB; rm = 100 selects the SIB byte.
                let sib = (2 << 6) | (index << 3) | base;

                if displacement == 0 {
                    self.byte(field | 0b100);
                    self.byte(sib);
                } else if let Ok(small) = i8::try_from(displacement) {
                    self.byte(0x40 | field | 0b100);
                    self.byte(sib);
                    self.byte(small.to_le_bytes()[0]);
                } else {
                    self.byte(0x80 | field | 0b100);
                    self.byte(sib);
                    self.bytes.extend_from_slice(&displacement.to_le_bytes());
                }
            }
            Operand::Memory(Memory::Relative(label)) => {
                self.byte(field | 0b101);
                self.fixups.push((self.bytes.len(), label));
                self.bytes.extend_from_slice(&[0; 4]);
            }
        }
    }

    /// Three-byte VEX instruction. The operands are the ModRM register, `vvvv` (the second
    /// source, or zero when unused) and the register or memory operand.
    fn vex(&mut self, encoding: Vex, (reg, vvvv, operand): (u8, u8, Operand)) {
        let base_extension = match operand {
            Operand::Register(register) => register >> 3,
            Operand::Memory(_) => 0,
        };
        let inverted = |bit: u8| (bit & 1) ^ 1;

        self.byte(0xC4);
        self.byte(
            (inverted(reg >> 3) << 7) | (1 << 6) | (inverted(base_extension) << 5) | encoding.map,
        );
        self.byte((((!vvvv) & 0xF) << 3) | (u8::from(encoding.wide) << 2) | encoding.prefix);
        self.byte(encoding.opcode);
        self.operand(reg, operand);
    }

    /// Legacy SSE instruction with registers below 8.
    fn sse(&mut self, form: Sse, (reg, operand): (u8, Operand)) {
        if let Some(prefix) = form.prefix {
            self.byte(prefix);
        }
        self.byte(0x0F);
        self.byte(form.opcode);
        self.operand(reg, operand);
    }

    /// `op r64, imm8` with the 83 /ext encoding (`ADD`, `SUB`, `CMP`).
    fn arithmetic(&mut self, (extension, register): (u8, u8), immediate: i8) {
        self.byte(0x48 | (register >> 3));
        self.byte(0x83);
        self.byte(0xC0 | (extension << 3) | (register & 7));
        self.byte(immediate.to_le_bytes()[0]);
    }

    /// `test r64, r64` of one register with itself.
    fn test(&mut self, register: u8) {
        let extension = register >> 3;
        self.byte(0x48 | (extension << 2) | extension);
        self.byte(0x85);
        self.byte(0xC0 | ((register & 7) << 3) | (register & 7));
    }

    /// Near jump (`0F 8x` conditional or `E9`) to `label`.
    fn jump(&mut self, condition: Option<u8>, label: Label) {
        match condition {
            Some(code) => {
                self.byte(0x0F);
                self.byte(code);
            }
            None => self.byte(0xE9),
        }

        self.fixups.push((self.bytes.len(), label));
        self.bytes.extend_from_slice(&[0; 4]);
    }

    fn memory(base: u8, displacement: i32) -> Operand {
        Operand::Memory(Memory::Indexed {
            base,
            index: RAX,
            displacement,
        })
    }

    /// Loop skeleton shared by both tiers: `rax` counts elements done, `r8` elements left.
    /// `wide` elements per unrolled iteration and `single` per remainder step.
    fn counted_loops(&mut self, (wide, single): (i8, i8), body: [fn(&mut Self); 2]) {
        self.byte(0x31);
        self.byte(0xC0); // xor eax, eax
        self.arithmetic((CMP, R8), wide);
        self.jump(Some(0x82), Label::Single); // jb

        self.bind(Label::Wide);
        body[0](self);
        self.arithmetic((ADD, RAX), wide);
        self.arithmetic((SUB, R8), wide);
        self.arithmetic((CMP, R8), wide);
        self.jump(Some(0x83), Label::Wide); // jae

        self.bind(Label::Single);
        self.arithmetic((CMP, R8), single);
        self.jump(Some(0x82), Label::Tail);
        body[1](self);
        self.arithmetic((ADD, RAX), single);
        self.arithmetic((SUB, R8), single);

        self.bind(Label::Tail);
        self.test(R8);
        self.jump(Some(0x84), Label::Done); // jz
    }

    pub(super) fn avx2_body(&mut self) {
        // Two vectors: left in ymm0/ymm1 is the first source of the add and then of the
        // multiply; the right operand is the second (memory) source.
        self.counted_loops(
            (16, 8),
            [
                |this| {
                    for (vector, displacement) in [(0u8, 0), (1, 32)] {
                        let load = |base| Self::memory(base, displacement);
                        this.vex(Vex::wide(0x10), (vector, 0, load(RDI)));
                        this.vex(Vex::wide(0x58), (vector, vector, load(RSI)));
                        this.vex(Vex::wide(0x59), (vector, vector, load(RDX)));
                    }
                    for (vector, displacement) in [(0u8, 0), (1, 32)] {
                        this.vex(
                            Vex::wide(0x11),
                            (vector, 0, Self::memory(RCX, displacement)),
                        );
                    }
                },
                |this| {
                    this.vex(Vex::wide(0x10), (0, 0, Self::memory(RDI, 0)));
                    this.vex(Vex::wide(0x58), (0, 0, Self::memory(RSI, 0)));
                    this.vex(Vex::wide(0x59), (0, 0, Self::memory(RDX, 0)));
                    this.vex(Vex::wide(0x11), (0, 0, Self::memory(RCX, 0)));
                },
            ],
        );

        // Tail of 1..=7 elements. mask = broadcast(left) > lane numbers, so lane i is
        // active when i < left. Masked-off lanes load as zero and are never stored.
        self.vex(Vex::narrow_66(0x6E), (2, 0, Operand::Register(R8)));
        self.vex(Vex::masked(0x58), (2, 0, Operand::Register(2)));
        self.vex(
            Vex::wide_66(0x66),
            (2, 2, Operand::Memory(Memory::Relative(Label::Lanes))),
        );
        self.vex(Vex::masked(0x2C), (0, 2, Self::memory(RDI, 0)));
        self.vex(Vex::masked(0x2C), (1, 2, Self::memory(RSI, 0)));
        self.vex(Vex::wide(0x58), (0, 0, Operand::Register(1)));
        self.vex(Vex::masked(0x2C), (1, 2, Self::memory(RDX, 0)));
        self.vex(Vex::wide(0x59), (0, 0, Operand::Register(1)));
        self.vex(Vex::masked(0x2E), (0, 2, Self::memory(RCX, 0)));

        self.bind(Label::Done);
        self.bytes.extend_from_slice(&[0xC5, 0xF8, 0x77]); // vzeroupper
        self.byte(0xC3); // ret

        // Constant: lane numbers 0..=7 as 32-bit integers, in this image so it lives and
        // dies with the code mapping.
        while !self.bytes.len().is_multiple_of(32) {
            self.byte(0xCC);
        }

        self.bind(Label::Lanes);
        for lane in 0u32..8 {
            self.bytes.extend_from_slice(&lane.to_le_bytes());
        }
    }

    pub(super) fn sse2_body(&mut self) {
        self.counted_loops(
            (8, 4),
            [
                |this| {
                    for (first, displacement) in [(0u8, 0), (1, 16)] {
                        this.sse(Sse::packed(0x10), (first, Self::memory(RDI, displacement)));
                        this.sse(
                            Sse::packed(0x10),
                            (first + 2, Self::memory(RSI, displacement)),
                        );
                        // Left is the destination and first source of addps and mulps.
                        this.sse(Sse::packed(0x58), (first, Operand::Register(first + 2)));
                        this.sse(
                            Sse::packed(0x10),
                            (first + 2, Self::memory(RDX, displacement)),
                        );
                        this.sse(Sse::packed(0x59), (first, Operand::Register(first + 2)));
                    }
                    for (first, displacement) in [(0u8, 0), (1, 16)] {
                        this.sse(Sse::packed(0x11), (first, Self::memory(RCX, displacement)));
                    }
                },
                |this| {
                    this.sse(Sse::packed(0x10), (0, Self::memory(RDI, 0)));
                    this.sse(Sse::packed(0x10), (1, Self::memory(RSI, 0)));
                    this.sse(Sse::packed(0x58), (0, Operand::Register(1)));
                    this.sse(Sse::packed(0x10), (1, Self::memory(RDX, 0)));
                    this.sse(Sse::packed(0x59), (0, Operand::Register(1)));
                    this.sse(Sse::packed(0x11), (0, Self::memory(RCX, 0)));
                },
            ],
        );

        // Scalar tail of 1..=3 elements, one at a time.
        self.bind(Label::Scalar);
        self.sse(Sse::scalar(0x10), (0, Self::memory(RDI, 0)));
        self.sse(Sse::scalar(0x10), (1, Self::memory(RSI, 0)));
        self.sse(Sse::scalar(0x58), (0, Operand::Register(1)));
        self.sse(Sse::scalar(0x10), (1, Self::memory(RDX, 0)));
        self.sse(Sse::scalar(0x59), (0, Operand::Register(1)));
        self.sse(Sse::scalar(0x11), (0, Self::memory(RCX, 0)));

        self.arithmetic((ADD, RAX), 1);
        self.arithmetic((SUB, R8), 1);
        self.jump(Some(0x85), Label::Scalar); // jnz

        self.bind(Label::Done);
        self.byte(0xC3); // ret
    }

    /// Resolves the relative fixups and returns the image.
    pub(super) fn finish(mut self) -> Result<Vec<u8>, TensorError> {
        for (position, label) in std::mem::take(&mut self.fixups) {
            let target = self.bound[label as usize]
                .ok_or_else(|| TensorError::catalog("emitted code refers to an unbound label"))?;
            let relative = i32::try_from(target as isize - (position as isize + 4))
                .map_err(|_| TensorError::catalog("emitted jump is out of range"))?;
            self.bytes[position..position + 4].copy_from_slice(&relative.to_le_bytes());
        }

        if self.bytes.len() > IMAGE_LIMIT {
            return Err(TensorError::catalog(
                "emitted code exceeds the one-page bound",
            ));
        }

        Ok(self.bytes)
    }
}
