//! Generated from `r03-03d05-probe-output.txt` (LibTorch 2.14): F32 results as IEEE bit patterns.

pub(crate) const PROBE: &[(&str, &[u32])] = &[
    ("cumsum cancel", &[0x4cbebc20, 0x4cbebc20, 0x3f800000]),
    ("cumprod cancel", &[0x4cbebc20, 0x4cbebc20, 0xda0e1bca]),
    (
        "cumsum nonfinite",
        &[0x3f800000, 0x7f800000, 0xffc00000, 0xffc00000],
    ),
    (
        "cumprod nonfinite",
        &[0x3f800000, 0x7f800000, 0xff800000, 0xff800000],
    ),
    ("cumsum nan", &[0x3f800000, 0x7fc00000, 0x7fc00000]),
    ("cumprod nan", &[0x3f800000, 0x7fc00000, 0x7fc00000]),
    ("cumsum negzero", &[0x00000000, 0x00000000, 0x00000000]),
    ("cumprod negzero", &[0x80000000, 0x00000000, 0x00000000]),
    (
        "cumsum overflow",
        &[0x7f61b1e6, 0x7f800000, 0x7f61b1e6, 0x7f61b1e6],
    ),
    (
        "cumprod overflow",
        &[0x7f61b1e6, 0x7f800000, 0xff800000, 0xff800000],
    ),
    (
        "cumsum mulback",
        &[0x60ad78ec, 0x612d78ec, 0x612d78ec, 0x612d78ec],
    ),
    (
        "cumprod mulback",
        &[0x60ad78ec, 0x7f800000, 0x60ad78ec, 0x3f800000],
    ),
    (
        "cumsum underflow",
        &[0x0da24260, 0x0e224260, 0x7149f2ca, 0x71c9f2ca],
    ),
    (
        "cumprod underflow",
        &[0x0da24260, 0x00000000, 0x0da24260, 0x3f800000],
    ),
    (
        "cumsum zero_inf",
        &[0x40000000, 0x40000000, 0x7f800000, 0x7f800000],
    ),
    (
        "cumprod zero_inf",
        &[0x40000000, 0x00000000, 0xffc00000, 0xffc00000],
    ),
    ("cumsum sub", &[0x00000001, 0x00000002, 0x40400000]),
    ("cumprod sub", &[0x00000001, 0x00000000, 0x00000000]),
    (
        "cumsum ones",
        &[0x3fc00000, 0xbf000000, 0x00000000, 0x40800000],
    ),
    (
        "cumprod ones",
        &[0x3fc00000, 0xc0400000, 0xbfc00000, 0xc0c00000],
    ),
    (
        "cumsum grad nozero seed signed",
        &[0x40800000, 0x40200000, 0x40900000, 0x40800000],
    ),
    (
        "cumprod grad nozero seed signed",
        &[0xc1300000, 0x41160000, 0xc2460000, 0xc0c00000],
    ),
    (
        "cumsum grad nozero seed inf",
        &[0x7f800000, 0x40400000, 0x40000000, 0x3f800000],
    ),
    (
        "cumprod grad nozero seed inf",
        &[0x7f800000, 0x40a80000, 0xc1700000, 0xbfc00000],
    ),
    (
        "cumsum grad nozero seed nan",
        &[0x7fc00000, 0x7fc00000, 0x40000000, 0x3f800000],
    ),
    (
        "cumprod grad nozero seed nan",
        &[0x7fc00000, 0x7fc00000, 0xc1700000, 0xbfc00000],
    ),
    (
        "cumsum grad nozero seed negzero",
        &[0x00000000, 0x00000000, 0x00000000, 0x00000000],
    ),
    (
        "cumprod grad nozero seed negzero",
        &[0x00000000, 0x80000000, 0x00000000, 0x00000000],
    ),
    (
        "cumsum grad nozero seed cancel",
        &[0x3f800000, 0xccbebc20, 0xccbebc20, 0x00000000],
    ),
    (
        "cumprod grad nozero seed cancel",
        &[0x4d3ebc20, 0xcc8f0d18, 0x4d8f0d18, 0x00000000],
    ),
    (
        "cumsum grad first0 seed signed",
        &[0x40800000, 0x40200000, 0x40900000, 0x40800000],
    ),
    (
        "cumprod grad first0 seed signed",
        &[0x42c10000, 0x00000000, 0x00000000, 0x00000000],
    ),
    (
        "cumsum grad first0 seed inf",
        &[0x7f800000, 0x40400000, 0x40000000, 0x3f800000],
    ),
    (
        "cumprod grad first0 seed inf",
        &[0x7f800000, 0x00000000, 0x00000000, 0x00000000],
    ),
    (
        "cumsum grad first0 seed nan",
        &[0x7fc00000, 0x7fc00000, 0x40000000, 0x3f800000],
    ),
    (
        "cumprod grad first0 seed nan",
        &[0x7fc00000, 0x00000000, 0x00000000, 0x00000000],
    ),
    (
        "cumsum grad first0 seed negzero",
        &[0x00000000, 0x00000000, 0x00000000, 0x00000000],
    ),
    (
        "cumprod grad first0 seed negzero",
        &[0x00000000, 0x00000000, 0x00000000, 0x00000000],
    ),
    (
        "cumsum grad first0 seed cancel",
        &[0x3f800000, 0xccbebc20, 0xccbebc20, 0x00000000],
    ),
    (
        "cumprod grad first0 seed cancel",
        &[0xcdee6b28, 0x00000000, 0x00000000, 0x00000000],
    ),
    (
        "cumsum grad mid0 seed signed",
        &[0x40800000, 0x40200000, 0x40900000, 0x40800000],
    ),
    (
        "cumprod grad mid0 seed signed",
        &[0x3fc00000, 0x42be0000, 0x00000000, 0x00000000],
    ),
    (
        "cumsum grad mid0 seed inf",
        &[0x7f800000, 0x40400000, 0x40000000, 0x3f800000],
    ),
    (
        "cumprod grad mid0 seed inf",
        &[0x7f800000, 0x42000000, 0x00000000, 0x00000000],
    ),
    (
        "cumsum grad mid0 seed nan",
        &[0x7fc00000, 0x7fc00000, 0x40000000, 0x3f800000],
    ),
    (
        "cumprod grad mid0 seed nan",
        &[0x3f800000, 0x7fc00000, 0x00000000, 0x00000000],
    ),
    (
        "cumsum grad mid0 seed negzero",
        &[0x00000000, 0x00000000, 0x00000000, 0x00000000],
    ),
    (
        "cumprod grad mid0 seed negzero",
        &[0x00000000, 0x00000000, 0x00000000, 0x00000000],
    ),
    (
        "cumsum grad mid0 seed cancel",
        &[0x3f800000, 0xccbebc20, 0xccbebc20, 0x00000000],
    ),
    (
        "cumprod grad mid0 seed cancel",
        &[0x4cbebc20, 0xce0f0d18, 0x00000000, 0x00000000],
    ),
    (
        "cumsum grad two0 seed signed",
        &[0x40800000, 0x40200000, 0x40900000, 0x40800000],
    ),
    (
        "cumprod grad two0 seed signed",
        &[0x3fc00000, 0xbf800000, 0x00000000, 0x00000000],
    ),
    (
        "cumsum grad two0 seed inf",
        &[0x7f800000, 0x40400000, 0x40000000, 0x3f800000],
    ),
    (
        "cumprod grad two0 seed inf",
        &[0x7f800000, 0x41000000, 0x00000000, 0x00000000],
    ),
    (
        "cumsum grad two0 seed nan",
        &[0x7fc00000, 0x7fc00000, 0x40000000, 0x3f800000],
    ),
    (
        "cumprod grad two0 seed nan",
        &[0x3f800000, 0x7fc00000, 0x00000000, 0x00000000],
    ),
    (
        "cumsum grad two0 seed negzero",
        &[0x00000000, 0x00000000, 0x00000000, 0x00000000],
    ),
    (
        "cumprod grad two0 seed negzero",
        &[0x00000000, 0x00000000, 0x00000000, 0x00000000],
    ),
    (
        "cumsum grad two0 seed cancel",
        &[0x3f800000, 0xccbebc20, 0xccbebc20, 0x00000000],
    ),
    (
        "cumprod grad two0 seed cancel",
        &[0x4cbebc20, 0xce0f0d18, 0x00000000, 0x00000000],
    ),
    (
        "cumsum grad last0 seed signed",
        &[0x40800000, 0x40200000, 0x40900000, 0x40800000],
    ),
    (
        "cumprod grad last0 seed signed",
        &[0x3fc00000, 0x00000000, 0x40400000, 0x42c00000],
    ),
    (
        "cumsum grad last0 seed inf",
        &[0x7f800000, 0x40400000, 0x40000000, 0x3f800000],
    ),
    (
        "cumprod grad last0 seed inf",
        &[0x7f800000, 0x41200000, 0x40c00000, 0x41c00000],
    ),
    (
        "cumsum grad last0 seed nan",
        &[0x7fc00000, 0x7fc00000, 0x40000000, 0x3f800000],
    ),
    (
        "cumprod grad last0 seed nan",
        &[0x7fc00000, 0x7fc00000, 0x40c00000, 0x41c00000],
    ),
    (
        "cumsum grad last0 seed negzero",
        &[0x00000000, 0x00000000, 0x00000000, 0x00000000],
    ),
    (
        "cumprod grad last0 seed negzero",
        &[0x00000000, 0x00000000, 0x00000000, 0x00000000],
    ),
    (
        "cumsum grad last0 seed cancel",
        &[0x3f800000, 0xccbebc20, 0xccbebc20, 0x00000000],
    ),
    (
        "cumprod grad last0 seed cancel",
        &[0xce832156, 0xce3ebc20, 0xce0f0d18, 0x00000000],
    ),
    (
        "cumsum grad nonfin seed signed",
        &[0x40800000, 0x40200000, 0x40900000, 0x40800000],
    ),
    (
        "cumprod grad nonfin seed signed",
        &[0xffc00000, 0xffc00000, 0x7f800000, 0x7f800000],
    ),
    (
        "cumsum grad nonfin seed inf",
        &[0x7f800000, 0x40400000, 0x40000000, 0x3f800000],
    ),
    (
        "cumprod grad nonfin seed inf",
        &[0x7f800000, 0xffc00000, 0x7f800000, 0x7f800000],
    ),
    (
        "cumsum grad nonfin seed nan",
        &[0x7fc00000, 0x7fc00000, 0x40000000, 0x3f800000],
    ),
    (
        "cumprod grad nonfin seed nan",
        &[0x7fc00000, 0x7fc00000, 0x7f800000, 0x7f800000],
    ),
    (
        "cumsum grad nonfin seed negzero",
        &[0x00000000, 0x00000000, 0x00000000, 0x00000000],
    ),
    (
        "cumprod grad nonfin seed negzero",
        &[0xffc00000, 0xffc00000, 0xffc00000, 0xffc00000],
    ),
    (
        "cumsum grad nonfin seed cancel",
        &[0x3f800000, 0xccbebc20, 0xccbebc20, 0x00000000],
    ),
    (
        "cumprod grad nonfin seed cancel",
        &[0xffc00000, 0xffc00000, 0xffc00000, 0xffc00000],
    ),
    (
        "cumsum grad zinf seed signed",
        &[0x40800000, 0x40200000, 0x40900000, 0x40800000],
    ),
    (
        "cumprod grad zinf seed signed",
        &[0xffc00000, 0x00000000, 0x00000000, 0x00000000],
    ),
    (
        "cumsum grad zinf seed inf",
        &[0x7f800000, 0x40400000, 0x40000000, 0x3f800000],
    ),
    (
        "cumprod grad zinf seed inf",
        &[0x7f800000, 0x00000000, 0x00000000, 0x00000000],
    ),
    (
        "cumsum grad zinf seed nan",
        &[0x7fc00000, 0x7fc00000, 0x40000000, 0x3f800000],
    ),
    (
        "cumprod grad zinf seed nan",
        &[0x7fc00000, 0x00000000, 0x00000000, 0x00000000],
    ),
    (
        "cumsum grad zinf seed negzero",
        &[0x00000000, 0x00000000, 0x00000000, 0x00000000],
    ),
    (
        "cumprod grad zinf seed negzero",
        &[0xffc00000, 0x00000000, 0x00000000, 0x00000000],
    ),
    (
        "cumsum grad zinf seed cancel",
        &[0x3f800000, 0xccbebc20, 0xccbebc20, 0x00000000],
    ),
    (
        "cumprod grad zinf seed cancel",
        &[0xffc00000, 0x00000000, 0x00000000, 0x00000000],
    ),
    (
        "cumsum grad nan seed signed",
        &[0x40800000, 0x40200000, 0x40900000, 0x40800000],
    ),
    (
        "cumprod grad nan seed signed",
        &[0x7fc00000, 0x7fc00000, 0x7fc00000, 0x7fc00000],
    ),
    (
        "cumsum grad nan seed inf",
        &[0x7f800000, 0x40400000, 0x40000000, 0x3f800000],
    ),
    (
        "cumprod grad nan seed inf",
        &[0x7fc00000, 0x7fc00000, 0x7fc00000, 0x7fc00000],
    ),
    (
        "cumsum grad nan seed nan",
        &[0x7fc00000, 0x7fc00000, 0x40000000, 0x3f800000],
    ),
    (
        "cumprod grad nan seed nan",
        &[0x7fc00000, 0x7fc00000, 0x7fc00000, 0x7fc00000],
    ),
    (
        "cumsum grad nan seed negzero",
        &[0x00000000, 0x00000000, 0x00000000, 0x00000000],
    ),
    (
        "cumprod grad nan seed negzero",
        &[0x7fc00000, 0x7fc00000, 0x7fc00000, 0x7fc00000],
    ),
    (
        "cumsum grad nan seed cancel",
        &[0x3f800000, 0xccbebc20, 0xccbebc20, 0x00000000],
    ),
    (
        "cumprod grad nan seed cancel",
        &[0x7fc00000, 0x7fc00000, 0x7fc00000, 0x7fc00000],
    ),
    (
        "cumsum m dim 0",
        &[
            0x3f800000, 0x40000000, 0x40400000, 0x40a00000, 0x40e00000, 0x41100000,
        ],
    ),
    (
        "cumprod m dim 0",
        &[
            0x3f800000, 0x40000000, 0x40400000, 0x40800000, 0x41200000, 0x41900000,
        ],
    ),
    (
        "cumsum m dim 1",
        &[
            0x3f800000, 0x40400000, 0x40c00000, 0x40800000, 0x41100000, 0x41700000,
        ],
    ),
    (
        "cumprod m dim 1",
        &[
            0x3f800000, 0x40000000, 0x40c00000, 0x40800000, 0x41a00000, 0x42f00000,
        ],
    ),
    (
        "cumsum m dim -1",
        &[
            0x3f800000, 0x40400000, 0x40c00000, 0x40800000, 0x41100000, 0x41700000,
        ],
    ),
    (
        "cumprod m dim -1",
        &[
            0x3f800000, 0x40000000, 0x40c00000, 0x40800000, 0x41a00000, 0x42f00000,
        ],
    ),
    (
        "cumsum m dim -2",
        &[
            0x3f800000, 0x40000000, 0x40400000, 0x40a00000, 0x40e00000, 0x41100000,
        ],
    ),
    (
        "cumprod m dim -2",
        &[
            0x3f800000, 0x40000000, 0x40400000, 0x40800000, 0x41200000, 0x41900000,
        ],
    ),
    ("cumsum rank0 dim0", &[0x40600000]),
    ("cumsum rank0 dim-1", &[0x40600000]),
    ("cumprod rank0 dim0", &[0x40600000]),
    ("cumsum empty [2,0] dim1", &[]),
    ("cumsum empty [0,3] dim1", &[]),
    ("amax nan", &[0x7fc00000]),
    ("amin nan", &[0x7fc00000]),
    ("amax all nan", &[0x7fc00000]),
    ("amax nan_first", &[0x7fc00000]),
    ("amin nan_first", &[0x7fc00000]),
    ("amax all nan_first", &[0x7fc00000]),
    ("amax negzero", &[0x80000000]),
    ("amin negzero", &[0x80000000]),
    ("amax all negzero", &[0x80000000]),
    ("amax zerofirst", &[0x00000000]),
    ("amin zerofirst", &[0x00000000]),
    ("amax all zerofirst", &[0x00000000]),
    ("amax inf", &[0x7f800000]),
    ("amin inf", &[0xff800000]),
    ("amax all inf", &[0x7f800000]),
    ("amax tie", &[0x40a00000]),
    ("amin tie", &[0x3f800000]),
    ("amax all tie", &[0x40a00000]),
    (
        "amax grad uniq seed 1.5",
        &[0x00000000, 0x3fc00000, 0x00000000],
    ),
    (
        "amin grad uniq seed 1.5",
        &[0x3fc00000, 0x00000000, 0x00000000],
    ),
    (
        "amax grad uniq seed -1.5",
        &[0x80000000, 0xbfc00000, 0x80000000],
    ),
    (
        "amin grad uniq seed -1.5",
        &[0xbfc00000, 0x80000000, 0x80000000],
    ),
    (
        "amax grad uniq seed inf",
        &[0xffc00000, 0x7f800000, 0xffc00000],
    ),
    (
        "amin grad uniq seed inf",
        &[0x7f800000, 0xffc00000, 0xffc00000],
    ),
    (
        "amax grad uniq seed nan",
        &[0x7fc00000, 0x7fc00000, 0x7fc00000],
    ),
    (
        "amin grad uniq seed nan",
        &[0x7fc00000, 0x7fc00000, 0x7fc00000],
    ),
    (
        "amax grad uniq seed negzero",
        &[0x00000000, 0x00000000, 0x00000000],
    ),
    (
        "amin grad uniq seed negzero",
        &[0x00000000, 0x00000000, 0x00000000],
    ),
    (
        "amax grad nan seed 1.5",
        &[0xffc00000, 0xffc00000, 0xffc00000],
    ),
    (
        "amin grad nan seed 1.5",
        &[0xffc00000, 0xffc00000, 0xffc00000],
    ),
    (
        "amax grad nan seed -1.5",
        &[0xffc00000, 0xffc00000, 0xffc00000],
    ),
    (
        "amin grad nan seed -1.5",
        &[0xffc00000, 0xffc00000, 0xffc00000],
    ),
    (
        "amax grad nan seed inf",
        &[0xffc00000, 0xffc00000, 0xffc00000],
    ),
    (
        "amin grad nan seed inf",
        &[0xffc00000, 0xffc00000, 0xffc00000],
    ),
    (
        "amax grad nan seed nan",
        &[0x7fc00000, 0x7fc00000, 0x7fc00000],
    ),
    (
        "amin grad nan seed nan",
        &[0x7fc00000, 0x7fc00000, 0x7fc00000],
    ),
    (
        "amax grad nan seed negzero",
        &[0xffc00000, 0xffc00000, 0xffc00000],
    ),
    (
        "amin grad nan seed negzero",
        &[0xffc00000, 0xffc00000, 0xffc00000],
    ),
    (
        "amax grad inf seed 1.5",
        &[0x00000000, 0x3fc00000, 0x00000000],
    ),
    (
        "amin grad inf seed 1.5",
        &[0x3fc00000, 0x00000000, 0x00000000],
    ),
    (
        "amax grad inf seed -1.5",
        &[0x80000000, 0xbfc00000, 0x80000000],
    ),
    (
        "amin grad inf seed -1.5",
        &[0xbfc00000, 0x80000000, 0x80000000],
    ),
    (
        "amax grad inf seed inf",
        &[0xffc00000, 0x7f800000, 0xffc00000],
    ),
    (
        "amin grad inf seed inf",
        &[0x7f800000, 0xffc00000, 0xffc00000],
    ),
    (
        "amax grad inf seed nan",
        &[0x7fc00000, 0x7fc00000, 0x7fc00000],
    ),
    (
        "amin grad inf seed nan",
        &[0x7fc00000, 0x7fc00000, 0x7fc00000],
    ),
    (
        "amax grad inf seed negzero",
        &[0x00000000, 0x00000000, 0x00000000],
    ),
    (
        "amin grad inf seed negzero",
        &[0x00000000, 0x00000000, 0x00000000],
    ),
    ("amax m dims 0,1", &[0x40c00000]),
    ("amax m keepdim", &[0x40400000, 0x40c00000]),
    ("amax rank0", &[0x40600000]),
    ("amax rank0 none", &[0x40600000]),
    ("amax empty [2,0] dim 0", &[]),
];
