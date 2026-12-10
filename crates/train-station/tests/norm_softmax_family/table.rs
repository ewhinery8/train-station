//! Generated from `r03-03d09-probe-output.txt` (LibTorch 2.14): F32 results as IEEE bit patterns.

pub(crate) const PROBE: &[(&str, &[u32])] = &[
    ("norm mix p0", &[0x40400000]),
    ("norm mix p0.5", &[0x41c48f00]),
    ("norm mix p1", &[0x41080000]),
    ("norm mix p1.5", &[0x40c2eb0c]),
    ("norm mix p2", &[0x40a70b7f]),
    ("norm mix p3", &[0x4091b126]),
    ("norm mix pinf", &[0x40800000]),
    ("norm mix pninf", &[0x00000000]),
    ("norm mix pn1", &[0x00000000]),
    ("norm mix pn0.5", &[0x00000000]),
    ("logsumexp mix", &[0x404f7d60]),
    (
        "softmax mix",
        &[0x3f48f809, 0x3a3ba87c, 0x3d201726, 0x3e335e6f],
    ),
    (
        "log_softmax mix",
        &[0xbe77d602, 0xc0e7beb0, 0xc04f7d60, 0xbfdefac0],
    ),
    ("norm zeros p0", &[0x00000000]),
    ("norm zeros p0.5", &[0x00000000]),
    ("norm zeros p1", &[0x00000000]),
    ("norm zeros p1.5", &[0x00000000]),
    ("norm zeros p2", &[0x00000000]),
    ("norm zeros p3", &[0x00000000]),
    ("norm zeros pinf", &[0x00000000]),
    ("norm zeros pninf", &[0x00000000]),
    ("norm zeros pn1", &[0x00000000]),
    ("norm zeros pn0.5", &[0x00000000]),
    ("logsumexp zeros", &[0x3f8c9f54]),
    ("softmax zeros", &[0x3eaaaaab, 0x3eaaaaab, 0x3eaaaaab]),
    ("log_softmax zeros", &[0xbf8c9f54, 0xbf8c9f54, 0xbf8c9f54]),
    ("norm nan p0", &[0x40400000]),
    ("norm nan p0.5", &[0x7fc00000]),
    ("norm nan p1", &[0x7fc00000]),
    ("norm nan p1.5", &[0x7fc00000]),
    ("norm nan p2", &[0x7fc00000]),
    ("norm nan p3", &[0x7fc00000]),
    ("norm nan pinf", &[0x7fc00000]),
    ("norm nan pninf", &[0x7fc00000]),
    ("norm nan pn1", &[0x7fc00000]),
    ("norm nan pn0.5", &[0x7fc00000]),
    ("logsumexp nan", &[0x7fc00000]),
    ("softmax nan", &[0xffffffff, 0x7fc00000, 0xffffffff]),
    ("log_softmax nan", &[0xffffffff, 0x7fc00000, 0xffffffff]),
    ("norm inf p0", &[0x40400000]),
    ("norm inf p0.5", &[0x7f800000]),
    ("norm inf p1", &[0x7f800000]),
    ("norm inf p1.5", &[0x7f800000]),
    ("norm inf p2", &[0x7f800000]),
    ("norm inf p3", &[0x7f800000]),
    ("norm inf pinf", &[0x7f800000]),
    ("norm inf pninf", &[0x3f800000]),
    ("norm inf pn1", &[0x3f2aaaab]),
    ("norm inf pn0.5", &[0x3eafb0cc]),
    ("logsumexp inf", &[0x7f800000]),
    ("softmax inf", &[0xffc00000, 0xffc00000, 0xffc00000]),
    ("log_softmax inf", &[0x7fc00000, 0xffc00000, 0x7fc00000]),
    ("norm ninf p0", &[0x40400000]),
    ("norm ninf p0.5", &[0x7f800000]),
    ("norm ninf p1", &[0x7f800000]),
    ("norm ninf p1.5", &[0x7f800000]),
    ("norm ninf p2", &[0x7f800000]),
    ("norm ninf p3", &[0x7f800000]),
    ("norm ninf pinf", &[0x7f800000]),
    ("norm ninf pninf", &[0x3f800000]),
    ("norm ninf pn1", &[0x3f2aaaab]),
    ("norm ninf pn0.5", &[0x3eafb0cc]),
    ("logsumexp ninf", &[0x40140c7b]),
    ("softmax ninf", &[0x3e89b2b1, 0x00000000, 0x3f3b26a8]),
    ("log_softmax ninf", &[0xbfa818f5, 0xff800000, 0xbea063d5]),
    ("norm infnan p0", &[0x40000000]),
    ("norm infnan p0.5", &[0x7fc00000]),
    ("norm infnan p1", &[0x7fc00000]),
    ("norm infnan p1.5", &[0x7fc00000]),
    ("norm infnan p2", &[0x7fc00000]),
    ("norm infnan p3", &[0x7fc00000]),
    ("norm infnan pinf", &[0x7fc00000]),
    ("norm infnan pninf", &[0x7fc00000]),
    ("norm infnan pn1", &[0x7fc00000]),
    ("norm infnan pn0.5", &[0x7fc00000]),
    ("logsumexp infnan", &[0x7fc00000]),
    ("softmax infnan", &[0xffffffff, 0x7fc00000]),
    ("log_softmax infnan", &[0xffffffff, 0x7fc00000]),
    ("norm allinf p0", &[0x40000000]),
    ("norm allinf p0.5", &[0x7f800000]),
    ("norm allinf p1", &[0x7f800000]),
    ("norm allinf p1.5", &[0x7f800000]),
    ("norm allinf p2", &[0x7f800000]),
    ("norm allinf p3", &[0x7f800000]),
    ("norm allinf pinf", &[0x7f800000]),
    ("norm allinf pninf", &[0x7f800000]),
    ("norm allinf pn1", &[0x7f800000]),
    ("norm allinf pn0.5", &[0x7f800000]),
    ("logsumexp allinf", &[0x7f800000]),
    ("softmax allinf", &[0xffc00000, 0xffc00000]),
    ("log_softmax allinf", &[0xffc00000, 0xffc00000]),
    ("norm allninf p0", &[0x40000000]),
    ("norm allninf p0.5", &[0x7f800000]),
    ("norm allninf p1", &[0x7f800000]),
    ("norm allninf p1.5", &[0x7f800000]),
    ("norm allninf p2", &[0x7f800000]),
    ("norm allninf p3", &[0x7f800000]),
    ("norm allninf pinf", &[0x7f800000]),
    ("norm allninf pninf", &[0x7f800000]),
    ("norm allninf pn1", &[0x7f800000]),
    ("norm allninf pn0.5", &[0x7f800000]),
    ("logsumexp allninf", &[0xff800000]),
    ("softmax allninf", &[0xffc00000, 0xffc00000]),
    ("log_softmax allninf", &[0xffc00000, 0xffc00000]),
    ("norm ninf0 p0", &[0x3f800000]),
    ("norm ninf0 p0.5", &[0x7f800000]),
    ("norm ninf0 p1", &[0x7f800000]),
    ("norm ninf0 p1.5", &[0x7f800000]),
    ("norm ninf0 p2", &[0x7f800000]),
    ("norm ninf0 p3", &[0x7f800000]),
    ("norm ninf0 pinf", &[0x7f800000]),
    ("norm ninf0 pninf", &[0x00000000]),
    ("norm ninf0 pn1", &[0x00000000]),
    ("norm ninf0 pn0.5", &[0x00000000]),
    ("logsumexp ninf0", &[0x00000000]),
    ("softmax ninf0", &[0x00000000, 0x3f800000]),
    ("log_softmax ninf0", &[0xff800000, 0x00000000]),
    ("norm big p0", &[0x40000000]),
    ("norm big p0.5", &[0x7249f2c9]),
    ("norm big p1", &[0x71c9f2ca]),
    ("norm big p1.5", &[0x7f800000]),
    ("norm big p2", &[0x7f800000]),
    ("norm big p3", &[0x7f800000]),
    ("norm big pinf", &[0x7149f2ca]),
    ("norm big pninf", &[0x7149f2ca]),
    ("norm big pn1", &[0x70c9f2ca]),
    ("norm big pn0.5", &[0x7049f2ca]),
    ("logsumexp big", &[0x7149f2ca]),
    ("softmax big", &[0x3f000000, 0x3f000000]),
    ("log_softmax big", &[0xbf317218, 0xbf317218]),
    ("norm tiny p0", &[0x40000000]),
    ("norm tiny p0.5", &[0x0ea24260]),
    ("norm tiny p1", &[0x0e224260]),
    ("norm tiny p1.5", &[0x0e214502]),
    ("norm tiny p2", &[0x00000000]),
    ("norm tiny p3", &[0x00000000]),
    ("norm tiny pinf", &[0x0da24260]),
    ("norm tiny pninf", &[0x0da24260]),
    ("norm tiny pn1", &[0x0d224260]),
    ("norm tiny pn0.5", &[0x0ca24260]),
    ("logsumexp tiny", &[0x3f317218]),
    ("softmax tiny", &[0x3f000000, 0x3f000000]),
    ("log_softmax tiny", &[0xbf317218, 0xbf317218]),
    ("norm negz p0", &[0x00000000]),
    ("norm negz p0.5", &[0x00000000]),
    ("norm negz p1", &[0x00000000]),
    ("norm negz p1.5", &[0x00000000]),
    ("norm negz p2", &[0x00000000]),
    ("norm negz p3", &[0x00000000]),
    ("norm negz pinf", &[0x00000000]),
    ("norm negz pninf", &[0x00000000]),
    ("norm negz pn1", &[0x00000000]),
    ("norm negz pn0.5", &[0x00000000]),
    ("logsumexp negz", &[0x3f317218]),
    ("softmax negz", &[0x3f000000, 0x3f000000]),
    ("log_softmax negz", &[0xbf317218, 0xbf317218]),
    ("norm sub p0", &[0x40000000]),
    ("norm sub p0.5", &[0x00045b08]),
    ("norm sub p1", &[0x00022d84]),
    ("norm sub p1.5", &[0x00000000]),
    ("norm sub p2", &[0x00000000]),
    ("norm sub p3", &[0x00000000]),
    ("norm sub pinf", &[0x000116c2]),
    ("norm sub pninf", &[0x000116c2]),
    ("norm sub pn1", &[0x00000000]),
    ("norm sub pn0.5", &[0x000045b1]),
    ("logsumexp sub", &[0x3f317218]),
    ("softmax sub", &[0x3f000000, 0x3f000000]),
    ("log_softmax sub", &[0xbf317218, 0xbf317218]),
    ("norm single p0", &[0x3f800000]),
    ("norm single p0.5", &[0x40a00000]),
    ("norm single p1", &[0x40a00000]),
    ("norm single p1.5", &[0x40a00000]),
    ("norm single p2", &[0x40a00000]),
    ("norm single p3", &[0x40a00000]),
    ("norm single pinf", &[0x40a00000]),
    ("norm single pninf", &[0x40a00000]),
    ("norm single pn1", &[0x40a00000]),
    ("norm single pn0.5", &[0x40a00000]),
    ("logsumexp single", &[0x40a00000]),
    ("softmax single", &[0x3f800000]),
    ("log_softmax single", &[0x00000000]),
    ("norm hi p0", &[0x40400000]),
    ("norm hi p0.5", &[0x44483eea]),
    ("norm hi p1", &[0x43858000]),
    ("norm hi p1.5", &[0x433921a2]),
    ("norm hi p2", &[0x431a28b5]),
    ("norm hi p3", &[0x43005efc]),
    ("norm hi pinf", &[0x42b40000]),
    ("norm hi pninf", &[0x42b00000]),
    ("norm hi pn1", &[0x41ed5038]),
    ("norm hi pn0.5", &[0x411e3655]),
    ("logsumexp hi", &[0x42b4d0b2]),
    ("softmax hi", &[0x3db861f3, 0x3e7a9a1a, 0x3f2a4d3b]),
    ("log_softmax hi", &[0xc01a1637, 0xbfb42c6e, 0xbed0b1ba]),
    ("norm lo p0", &[0x40000000]),
    ("norm lo p0.5", &[0x7249f2c9]),
    ("norm lo p1", &[0x71c9f2ca]),
    ("norm lo p1.5", &[0x7f800000]),
    ("norm lo p2", &[0x7f800000]),
    ("norm lo p3", &[0x7f800000]),
    ("norm lo pinf", &[0x7149f2ca]),
    ("norm lo pninf", &[0x7149f2ca]),
    ("norm lo pn1", &[0x70c9f2ca]),
    ("norm lo pn0.5", &[0x7049f2ca]),
    ("logsumexp lo", &[0xf149f2ca]),
    ("softmax lo", &[0x3f000000, 0x3f000000]),
    ("log_softmax lo", &[0xbf317218, 0xbf317218]),
    ("norm huge p0", &[0x40000000]),
    ("norm huge p0.5", &[0x7f800000]),
    ("norm huge p1", &[0x7f800000]),
    ("norm huge p1.5", &[0x7f800000]),
    ("norm huge p2", &[0x7f800000]),
    ("norm huge p3", &[0x7f800000]),
    ("norm huge pinf", &[0x7f61b1e6]),
    ("norm huge pninf", &[0x7f61b1e6]),
    ("norm huge pn1", &[0x7ee1b1e7]),
    ("norm huge pn0.5", &[0x7e61b1e5]),
    ("logsumexp huge", &[0x7f61b1e6]),
    ("softmax huge", &[0x3f000000, 0x3f000000]),
    ("log_softmax huge", &[0xbf317218, 0xbf317218]),
    ("norm gap p0", &[0x3f800000]),
    ("norm gap p0.5", &[0x41f00001]),
    ("norm gap p1", &[0x41f00000]),
    ("norm gap p1.5", &[0x41f00002]),
    ("norm gap p2", &[0x41f00000]),
    ("norm gap p3", &[0x41f00002]),
    ("norm gap pinf", &[0x41f00000]),
    ("norm gap pninf", &[0x00000000]),
    ("norm gap pn1", &[0x00000000]),
    ("norm gap pn0.5", &[0x00000000]),
    ("logsumexp gap", &[0x00000000]),
    ("softmax gap", &[0x3f800000, 0x29d2b706]),
    ("log_softmax gap", &[0x00000000, 0xc1f00000]),
    ("norm deep p0", &[0x40000000]),
    ("norm deep p0.5", &[0x4579ffff]),
    ("norm deep p1", &[0x44fa0000]),
    ("norm deep p1.5", &[0x44c66cd8]),
    ("norm deep p2", &[0x44b0c6d6]),
    ("norm deep p3", &[0x449d7d7b]),
    ("norm deep pinf", &[0x447a0000]),
    ("norm deep pninf", &[0x447a0000]),
    ("norm deep pn1", &[0x43f9ffff]),
    ("norm deep pn0.5", &[0x437a0002]),
    ("logsumexp deep", &[0xc479d3a3]),
    ("softmax deep", &[0x3f000000, 0x3f000000]),
    ("log_softmax deep", &[0xbf317218, 0xbf317218]),
    ("norm ramp p0", &[0x42140000]),
    ("norm ramp p0.5", &[0x458314cf]),
    ("norm ramp p1", &[0x42ff8f5c]),
    ("norm ramp p1.5", &[0x4226e8c4]),
    ("norm ramp p2", &[0x41c2e7a9]),
    ("norm ramp p3", &[0x4169fef7]),
    ("norm ramp pinf", &[0x40ea3d70]),
    ("norm ramp pninf", &[0x3da3d700]),
    ("norm ramp pn1", &[0x3d0146f6]),
    ("norm ramp pn0.5", &[0x3ab2ed3f]),
    ("logsumexp ramp", &[0x4107e598]),
    (
        "softmax ramp",
        &[
            0x350842aa, 0x354544d5, 0x358ecbe5, 0x35cebb48, 0x3615a564, 0x3658a5e1, 0x369cd309,
            0x36e30a40, 0x372458ca, 0x376dee3a, 0x37ac3aeb, 0x37f957f1, 0x38347de4, 0x3882a6e6,
            0x38bd2647, 0x3908eb4d, 0x394638f8, 0x398f7c9f, 0x39cfbb15, 0x3a165e9d, 0x3a59b1fb,
            0x3a9d951a, 0x3ae4233c, 0x3b25242f, 0x3b6f14b1, 0x3bad1012, 0x3bfa8c88, 0x3c355d3a,
            0x3c8348a0, 0x3cbe105e, 0x3d0994c0, 0x3d472e4b, 0x3d902e34, 0x3dd0bc2c, 0x3e1718b1,
            0x3e5abf5f, 0x3e9e581c,
        ],
    ),
    (
        "log_softmax ramp",
        &[
            0xc167e598, 0xc161fa13, 0xc15c0e8e, 0xc1562308, 0xc1503784, 0xc14a4bfe, 0xc1446079,
            0xc13e74f4, 0xc138896f, 0xc1329dea, 0xc12cb265, 0xc126c6e0, 0xc120db5a, 0xc11aefd6,
            0xc1150450, 0xc10f18cb, 0xc1092d46, 0xc10341c1, 0xc0faac78, 0xc0eed56d, 0xc0e2fe63,
            0xc0d72759, 0xc0cb504e, 0xc0bf7944, 0xc0b3a23a, 0xc0a7cb30, 0xc09bf426, 0xc0901d1c,
            0xc0844610, 0xc070de0c, 0xc0592ff8, 0xc04181e4, 0xc029d3d0, 0xc01225bc, 0xbff4ef51,
            0xbfc59329, 0xbf963701,
        ],
    ),
    ("norm infninf p0", &[0x40000000]),
    ("norm infninf p0.5", &[0x7f800000]),
    ("norm infninf p1", &[0x7f800000]),
    ("norm infninf p1.5", &[0x7f800000]),
    ("norm infninf p2", &[0x7f800000]),
    ("norm infninf p3", &[0x7f800000]),
    ("norm infninf pinf", &[0x7f800000]),
    ("norm infninf pninf", &[0x7f800000]),
    ("norm infninf pn1", &[0x7f800000]),
    ("norm infninf pn0.5", &[0x7f800000]),
    ("logsumexp infninf", &[0x7f800000]),
    ("softmax infninf", &[0xffc00000, 0xffc00000]),
    ("log_softmax infninf", &[0xffc00000, 0x7fc00000]),
    ("norm ninfnan p0", &[0x40000000]),
    ("norm ninfnan p0.5", &[0x7fc00000]),
    ("norm ninfnan p1", &[0x7fc00000]),
    ("norm ninfnan p1.5", &[0x7fc00000]),
    ("norm ninfnan p2", &[0x7fc00000]),
    ("norm ninfnan p3", &[0x7fc00000]),
    ("norm ninfnan pinf", &[0x7fc00000]),
    ("norm ninfnan pninf", &[0x7fc00000]),
    ("norm ninfnan pn1", &[0x7fc00000]),
    ("norm ninfnan pn0.5", &[0x7fc00000]),
    ("logsumexp ninfnan", &[0x7fc00000]),
    ("softmax ninfnan", &[0xffffffff, 0x7fc00000]),
    ("log_softmax ninfnan", &[0xffffffff, 0x7fc00000]),
    ("norm mixed p0", &[0x40400000]),
    ("norm mixed p0.5", &[0x7149f2c9]),
    ("norm mixed p1", &[0x7149f2ca]),
    ("norm mixed p1.5", &[0x7f800000]),
    ("norm mixed p2", &[0x7f800000]),
    ("norm mixed p3", &[0x7f800000]),
    ("norm mixed pinf", &[0x7149f2ca]),
    ("norm mixed pninf", &[0x3f800000]),
    ("norm mixed pn1", &[0x3f555555]),
    ("norm mixed pn0.5", &[0x3ef4754e]),
    ("logsumexp mixed", &[0x7149f2ca]),
    ("softmax mixed", &[0x3f800000, 0x00000000, 0x00000000]),
    ("log_softmax mixed", &[0x00000000, 0xf149f2ca, 0xf149f2ca]),
    ("norm axes all p0.000000", &[0x40c00000]),
    ("norm axes all keep p0.000000", &[0x40c00000]),
    ("norm dim0 p0.000000", &[0x40000000, 0x40000000, 0x40000000]),
    (
        "norm dim0 keep p0.000000",
        &[0x40000000, 0x40000000, 0x40000000],
    ),
    ("norm dim1 p0.000000", &[0x40400000, 0x40400000]),
    ("norm dim1 keep p0.000000", &[0x40400000, 0x40400000]),
    ("norm dim-1 p0.000000", &[0x40400000, 0x40400000]),
    ("norm dim-1 keep p0.000000", &[0x40400000, 0x40400000]),
    (
        "norm dim-2 p0.000000",
        &[0x40000000, 0x40000000, 0x40000000],
    ),
    (
        "norm dim-2 keep p0.000000",
        &[0x40000000, 0x40000000, 0x40000000],
    ),
    ("norm dims01 p0.000000", &[0x40c00000]),
    ("norm dims01 keep p0.000000", &[0x40c00000]),
    ("norm view dim0 p0.000000", &[0x40400000, 0x40400000]),
    (
        "norm view dim1 p0.000000",
        &[0x40000000, 0x40000000, 0x40000000],
    ),
    ("norm axes all p1.000000", &[0x41a80000]),
    ("norm axes all keep p1.000000", &[0x41a80000]),
    ("norm dim0 p1.000000", &[0x40a00000, 0x40e00000, 0x41100000]),
    (
        "norm dim0 keep p1.000000",
        &[0x40a00000, 0x40e00000, 0x41100000],
    ),
    ("norm dim1 p1.000000", &[0x40c00000, 0x41700000]),
    ("norm dim1 keep p1.000000", &[0x40c00000, 0x41700000]),
    ("norm dim-1 p1.000000", &[0x40c00000, 0x41700000]),
    ("norm dim-1 keep p1.000000", &[0x40c00000, 0x41700000]),
    (
        "norm dim-2 p1.000000",
        &[0x40a00000, 0x40e00000, 0x41100000],
    ),
    (
        "norm dim-2 keep p1.000000",
        &[0x40a00000, 0x40e00000, 0x41100000],
    ),
    ("norm dims01 p1.000000", &[0x41a80000]),
    ("norm dims01 keep p1.000000", &[0x41a80000]),
    ("norm view dim0 p1.000000", &[0x40c00000, 0x41700000]),
    (
        "norm view dim1 p1.000000",
        &[0x40a00000, 0x40e00000, 0x41100000],
    ),
    ("norm axes all p2.000000", &[0x4118a15a]),
    ("norm axes all keep p2.000000", &[0x4118a15a]),
    ("norm dim0 p2.000000", &[0x4083f07b, 0x40ac5345, 0x40d6a99b]),
    (
        "norm dim0 keep p2.000000",
        &[0x4083f07b, 0x40ac5345, 0x40d6a99b],
    ),
    ("norm dim1 p2.000000", &[0x406f7751, 0x410c6641]),
    ("norm dim1 keep p2.000000", &[0x406f7751, 0x410c6641]),
    ("norm dim-1 p2.000000", &[0x406f7751, 0x410c6641]),
    ("norm dim-1 keep p2.000000", &[0x406f7751, 0x410c6641]),
    (
        "norm dim-2 p2.000000",
        &[0x4083f07b, 0x40ac5345, 0x40d6a99b],
    ),
    (
        "norm dim-2 keep p2.000000",
        &[0x4083f07b, 0x40ac5345, 0x40d6a99b],
    ),
    ("norm dims01 p2.000000", &[0x4118a15a]),
    ("norm dims01 keep p2.000000", &[0x4118a15a]),
    ("norm view dim0 p2.000000", &[0x406f7751, 0x410c6641]),
    (
        "norm view dim1 p2.000000",
        &[0x4083f07b, 0x40ac5345, 0x40d6a99b],
    ),
    ("norm axes all p3.000000", &[0x40f392be]),
    ("norm axes all keep p3.000000", &[0x40f392be]),
    ("norm dim0 p3.000000", &[0x4080a9c9, 0x40a357cf, 0x40c7b025]),
    (
        "norm dim0 keep p3.000000",
        &[0x4080a9c9, 0x40a357cf, 0x40c7b025],
    ),
    ("norm dim1 p3.000000", &[0x405352c7, 0x40ecc1a2]),
    ("norm dim1 keep p3.000000", &[0x405352c7, 0x40ecc1a2]),
    ("norm dim-1 p3.000000", &[0x405352c7, 0x40ecc1a2]),
    ("norm dim-1 keep p3.000000", &[0x405352c7, 0x40ecc1a2]),
    (
        "norm dim-2 p3.000000",
        &[0x4080a9c9, 0x40a357cf, 0x40c7b025],
    ),
    (
        "norm dim-2 keep p3.000000",
        &[0x4080a9c9, 0x40a357cf, 0x40c7b025],
    ),
    ("norm dims01 p3.000000", &[0x40f392be]),
    ("norm dims01 keep p3.000000", &[0x40f392be]),
    ("norm view dim0 p3.000000", &[0x405352c7, 0x40ecc1a2]),
    (
        "norm view dim1 p3.000000",
        &[0x4080a9c9, 0x40a357cf, 0x40c7b025],
    ),
    ("norm axes all p0.500000", &[0x42eaa821]),
    ("norm axes all keep p0.500000", &[0x42eaa821]),
    ("norm dim0 p0.500000", &[0x41100000, 0x41553160, 0x418be1db]),
    (
        "norm dim0 keep p0.500000",
        &[0x41100000, 0x41553160, 0x418be1db],
    ),
    ("norm dim1 p0.500000", &[0x41898836, 0x4232c966]),
    ("norm dim1 keep p0.500000", &[0x41898836, 0x4232c966]),
    ("norm dim-1 p0.500000", &[0x41898836, 0x4232c966]),
    ("norm dim-1 keep p0.500000", &[0x41898836, 0x4232c966]),
    (
        "norm dim-2 p0.500000",
        &[0x41100000, 0x41553160, 0x418be1db],
    ),
    (
        "norm dim-2 keep p0.500000",
        &[0x41100000, 0x41553160, 0x418be1db],
    ),
    ("norm dims01 p0.500000", &[0x42eaa821]),
    ("norm dims01 keep p0.500000", &[0x42eaa821]),
    ("norm view dim0 p0.500000", &[0x41898836, 0x4232c966]),
    (
        "norm view dim1 p0.500000",
        &[0x41100000, 0x41553160, 0x418be1db],
    ),
    ("norm axes all pinf", &[0x40c00000]),
    ("norm axes all keep pinf", &[0x40c00000]),
    ("norm dim0 pinf", &[0x40800000, 0x40a00000, 0x40c00000]),
    ("norm dim0 keep pinf", &[0x40800000, 0x40a00000, 0x40c00000]),
    ("norm dim1 pinf", &[0x40400000, 0x40c00000]),
    ("norm dim1 keep pinf", &[0x40400000, 0x40c00000]),
    ("norm dim-1 pinf", &[0x40400000, 0x40c00000]),
    ("norm dim-1 keep pinf", &[0x40400000, 0x40c00000]),
    ("norm dim-2 pinf", &[0x40800000, 0x40a00000, 0x40c00000]),
    (
        "norm dim-2 keep pinf",
        &[0x40800000, 0x40a00000, 0x40c00000],
    ),
    ("norm dims01 pinf", &[0x40c00000]),
    ("norm dims01 keep pinf", &[0x40c00000]),
    ("norm view dim0 pinf", &[0x40400000, 0x40c00000]),
    ("norm view dim1 pinf", &[0x40800000, 0x40a00000, 0x40c00000]),
    ("logsumexp dim0", &[0x40818e07, 0x40a18e07, 0x40c18e07]),
    ("logsumexp view dim0", &[0x405a1637, 0x40cd0b1c]),
    ("logsumexp dim0 keep", &[0x40818e07, 0x40a18e07, 0x40c18e07]),
    ("logsumexp view dim0 keep", &[0x405a1637, 0x40cd0b1c]),
    (
        "softmax dim0",
        &[
            0x3d4241a2, 0x3d4241a2, 0x3d4241a2, 0x3f73dbe6, 0x3f73dbe6, 0x3f73dbe6,
        ],
    ),
    (
        "log_softmax dim0",
        &[
            0xc0431c0e, 0xc0431c0e, 0xc0431c0e, 0xbd470382, 0xbd470382, 0xbd470382,
        ],
    ),
    (
        "softmax view dim0",
        &[
            0x3db861f3, 0x3db861f3, 0x3e7a9a1a, 0x3e7a9a1a, 0x3f2a4d3b, 0x3f2a4d3b,
        ],
    ),
    (
        "log_softmax view dim0",
        &[
            0xc01a1637, 0xc01a1637, 0xbfb42c6e, 0xbfb42c6e, 0xbed0b1ba, 0xbed0b1ba,
        ],
    ),
    ("logsumexp dim1", &[0x405a1637, 0x40cd0b1c]),
    ("logsumexp view dim1", &[0x40818e07, 0x40a18e07, 0x40c18e07]),
    ("logsumexp dim1 keep", &[0x405a1637, 0x40cd0b1c]),
    (
        "logsumexp view dim1 keep",
        &[0x40818e07, 0x40a18e07, 0x40c18e07],
    ),
    (
        "softmax dim1",
        &[
            0x3db861f3, 0x3e7a9a1a, 0x3f2a4d3b, 0x3db861f3, 0x3e7a9a1a, 0x3f2a4d3b,
        ],
    ),
    (
        "log_softmax dim1",
        &[
            0xc01a1637, 0xbfb42c6e, 0xbed0b1ba, 0xc01a1637, 0xbfb42c6e, 0xbed0b1ba,
        ],
    ),
    (
        "softmax view dim1",
        &[
            0x3d4241a2, 0x3f73dbe6, 0x3d4241a2, 0x3f73dbe6, 0x3d4241a2, 0x3f73dbe6,
        ],
    ),
    (
        "log_softmax view dim1",
        &[
            0xc0431c0e, 0xbd470382, 0xc0431c0e, 0xbd470382, 0xc0431c0e, 0xbd470382,
        ],
    ),
    ("logsumexp dim-1", &[0x405a1637, 0x40cd0b1c]),
    (
        "logsumexp view dim-1",
        &[0x40818e07, 0x40a18e07, 0x40c18e07],
    ),
    ("logsumexp dim-1 keep", &[0x405a1637, 0x40cd0b1c]),
    (
        "logsumexp view dim-1 keep",
        &[0x40818e07, 0x40a18e07, 0x40c18e07],
    ),
    (
        "softmax dim-1",
        &[
            0x3db861f3, 0x3e7a9a1a, 0x3f2a4d3b, 0x3db861f3, 0x3e7a9a1a, 0x3f2a4d3b,
        ],
    ),
    (
        "log_softmax dim-1",
        &[
            0xc01a1637, 0xbfb42c6e, 0xbed0b1ba, 0xc01a1637, 0xbfb42c6e, 0xbed0b1ba,
        ],
    ),
    (
        "softmax view dim-1",
        &[
            0x3d4241a2, 0x3f73dbe6, 0x3d4241a2, 0x3f73dbe6, 0x3d4241a2, 0x3f73dbe6,
        ],
    ),
    (
        "log_softmax view dim-1",
        &[
            0xc0431c0e, 0xbd470382, 0xc0431c0e, 0xbd470382, 0xc0431c0e, 0xbd470382,
        ],
    ),
    ("logsumexp dim-2", &[0x40818e07, 0x40a18e07, 0x40c18e07]),
    ("logsumexp view dim-2", &[0x405a1637, 0x40cd0b1c]),
    (
        "logsumexp dim-2 keep",
        &[0x40818e07, 0x40a18e07, 0x40c18e07],
    ),
    ("logsumexp view dim-2 keep", &[0x405a1637, 0x40cd0b1c]),
    (
        "softmax dim-2",
        &[
            0x3d4241a2, 0x3d4241a2, 0x3d4241a2, 0x3f73dbe6, 0x3f73dbe6, 0x3f73dbe6,
        ],
    ),
    (
        "log_softmax dim-2",
        &[
            0xc0431c0e, 0xc0431c0e, 0xc0431c0e, 0xbd470382, 0xbd470382, 0xbd470382,
        ],
    ),
    (
        "softmax view dim-2",
        &[
            0x3db861f3, 0x3db861f3, 0x3e7a9a1a, 0x3e7a9a1a, 0x3f2a4d3b, 0x3f2a4d3b,
        ],
    ),
    (
        "log_softmax view dim-2",
        &[
            0xc01a1637, 0xc01a1637, 0xbfb42c6e, 0xbfb42c6e, 0xbed0b1ba, 0xbed0b1ba,
        ],
    ),
    ("logsumexp rank0 dim0", &[0x40200000]),
    ("softmax rank0 dim0", &[0x3f800000]),
    ("log_softmax rank0 dim0", &[0x00000000]),
    ("logsumexp rank0 dim-1", &[0x40200000]),
    ("softmax rank0 dim-1", &[0x3f800000]),
    ("log_softmax rank0 dim-1", &[0x00000000]),
    ("logsumexp rank0 keep", &[0x40200000]),
    ("norm rank0 p0.000000", &[0x3f800000]),
    ("norm rank0 dim0 p0.000000", &[0x3f800000]),
    ("norm empty1 p0.000000", &[0x00000000]),
    ("norm empty2 dim1 p0.000000", &[0x00000000, 0x00000000]),
    ("norm empty2 dim0 p0.000000", &[]),
    (
        "norm empty3 dim0 p0.000000",
        &[0x00000000, 0x00000000, 0x00000000],
    ),
    ("norm empty3 dim1 p0.000000", &[]),
    ("norm empty2 all p0.000000", &[0x00000000]),
    ("norm rank0 p1.000000", &[0x40200000]),
    ("norm rank0 dim0 p1.000000", &[0x40200000]),
    ("norm empty1 p1.000000", &[0x00000000]),
    ("norm empty2 dim1 p1.000000", &[0x00000000, 0x00000000]),
    ("norm empty2 dim0 p1.000000", &[]),
    (
        "norm empty3 dim0 p1.000000",
        &[0x00000000, 0x00000000, 0x00000000],
    ),
    ("norm empty3 dim1 p1.000000", &[]),
    ("norm empty2 all p1.000000", &[0x00000000]),
    ("norm rank0 p2.000000", &[0x40200000]),
    ("norm rank0 dim0 p2.000000", &[0x40200000]),
    ("norm empty1 p2.000000", &[0x00000000]),
    ("norm empty2 dim1 p2.000000", &[0x00000000, 0x00000000]),
    ("norm empty2 dim0 p2.000000", &[]),
    (
        "norm empty3 dim0 p2.000000",
        &[0x00000000, 0x00000000, 0x00000000],
    ),
    ("norm empty3 dim1 p2.000000", &[]),
    ("norm empty2 all p2.000000", &[0x00000000]),
    ("norm rank0 p3.000000", &[0x40200000]),
    ("norm rank0 dim0 p3.000000", &[0x40200000]),
    ("norm empty1 p3.000000", &[0x00000000]),
    ("norm empty2 dim1 p3.000000", &[0x00000000, 0x00000000]),
    ("norm empty2 dim0 p3.000000", &[]),
    (
        "norm empty3 dim0 p3.000000",
        &[0x00000000, 0x00000000, 0x00000000],
    ),
    ("norm empty3 dim1 p3.000000", &[]),
    ("norm empty2 all p3.000000", &[0x00000000]),
    ("norm rank0 pinf", &[0x40200000]),
    ("norm rank0 dim0 pinf", &[0x40200000]),
    ("norm empty2 dim0 pinf", &[]),
    ("norm empty3 dim1 pinf", &[]),
    ("norm rank0 p-1.000000", &[0x40200000]),
    ("norm rank0 dim0 p-1.000000", &[0x40200000]),
    ("norm empty2 dim0 p-1.000000", &[]),
    ("norm empty3 dim1 p-1.000000", &[]),
    ("logsumexp empty1", &[0xff800000]),
    ("logsumexp empty2 dim1", &[0xff800000, 0xff800000]),
    ("logsumexp empty2 dim0", &[]),
    (
        "logsumexp empty3 dim0",
        &[0xff800000, 0xff800000, 0xff800000],
    ),
    ("logsumexp empty3 dim1", &[]),
    ("softmax empty1", &[]),
    ("softmax empty2 dim1", &[]),
    ("softmax empty3 dim0", &[]),
    ("log_softmax empty1", &[]),
    ("log_softmax empty2 dim1", &[]),
    ("log_softmax empty3 dim0", &[]),
    (
        "softmax grad mix seed signed",
        &[0xbe9f4c07, 0xbb36cb4e, 0xbd5f89b1, 0x3ebcaaca],
    ),
    (
        "log_softmax grad mix seed signed",
        &[0xbfd1f012, 0xc0002eea, 0x3eaff46c, 0x40532864],
    ),
    (
        "norm grad mix seed signed p1.000000",
        &[0x3fc00000, 0xbfc00000, 0x00000000, 0x3fc00000],
    ),
    (
        "norm grad mix seed signed p2.000000",
        &[0x3f5caee4, 0xbf931f43, 0x00000000, 0x3edcaee4],
    ),
    (
        "norm grad mix seed signed p3.000000",
        &[0x3f26b9c3, 0xbf943358, 0x00000000, 0x3e26b9c3],
    ),
    (
        "norm grad mix seed signed p0.500000",
        &[0x40895de3, 0xc06ded1b, 0x00000000, 0x40c24413],
    ),
    (
        "softmax grad mix seed inf",
        &[0xffc00000, 0xff800000, 0xff800000, 0xff800000],
    ),
    (
        "log_softmax grad mix seed inf",
        &[0xffc00000, 0xff800000, 0xff800000, 0xff800000],
    ),
    (
        "norm grad mix seed inf p1.000000",
        &[0x7f800000, 0xff800000, 0xffc00000, 0x7f800000],
    ),
    (
        "norm grad mix seed inf p2.000000",
        &[0x7f800000, 0xff800000, 0xffc00000, 0x7f800000],
    ),
    (
        "norm grad mix seed inf p3.000000",
        &[0x7f800000, 0xff800000, 0xffc00000, 0x7f800000],
    ),
    (
        "norm grad mix seed inf p0.500000",
        &[0x7f800000, 0xff800000, 0xffc00000, 0x7f800000],
    ),
    (
        "softmax grad mix seed nan",
        &[0x7fc00000, 0x7fc00000, 0x7fc00000, 0x7fc00000],
    ),
    (
        "log_softmax grad mix seed nan",
        &[0x7fc00000, 0x7fc00000, 0x7fc00000, 0x7fc00000],
    ),
    (
        "norm grad mix seed nan p1.000000",
        &[0x3f800000, 0xbf800000, 0x00000000, 0x3f800000],
    ),
    (
        "norm grad mix seed nan p2.000000",
        &[0x3f131f43, 0xbf4429af, 0x00000000, 0x3e931f43],
    ),
    (
        "norm grad mix seed nan p3.000000",
        &[0x3ede4d04, 0xbf4599cb, 0x00000000, 0x3dde4d04],
    ),
    (
        "norm grad mix seed nan p0.500000",
        &[0x403727da, 0xc01e9e12, 0x00000000, 0x408182b7],
    ),
    (
        "softmax grad mix seed negzero",
        &[0x00000000, 0x00000000, 0x00000000, 0x00000000],
    ),
    (
        "log_softmax grad mix seed negzero",
        &[0x00000000, 0x00000000, 0x00000000, 0x00000000],
    ),
    (
        "norm grad mix seed negzero p1.000000",
        &[0x80000000, 0x00000000, 0x80000000, 0x80000000],
    ),
    (
        "norm grad mix seed negzero p2.000000",
        &[0x80000000, 0x00000000, 0x80000000, 0x80000000],
    ),
    (
        "norm grad mix seed negzero p3.000000",
        &[0x80000000, 0x00000000, 0x80000000, 0x80000000],
    ),
    (
        "norm grad mix seed negzero p0.500000",
        &[0x80000000, 0x00000000, 0x80000000, 0x80000000],
    ),
    (
        "softmax grad mix seed cancel",
        &[0x4b9828b9, 0xc7509783, 0xcad04048, 0xcb4760be],
    ),
    (
        "log_softmax grad mix seed cancel",
        &[0x4cbebc20, 0x3f800000, 0xccbebc20, 0x00000000],
    ),
    (
        "norm grad mix seed cancel p1.000000",
        &[0x4cbebc20, 0xccbebc20, 0x00000000, 0x4cbebc20],
    ),
    (
        "norm grad mix seed cancel p2.000000",
        &[0x4c5b3aa2, 0xcc922717, 0x00000000, 0x4bdb3aa2],
    ),
    (
        "norm grad mix seed cancel p3.000000",
        &[0x4c25a085, 0xcc93395a, 0x00000000, 0x4b25a085],
    ),
    (
        "norm grad mix seed cancel p0.500000",
        &[0x4d88762b, 0xcd6c5bc3, 0x00000000, 0x4dc0fc61],
    ),
    (
        "softmax grad big seed signed",
        &[0x3f600000, 0xbf600000, 0x00000000, 0x00000000],
    ),
    (
        "log_softmax grad big seed signed",
        &[0xbf000000, 0xc0800000, 0x3f000000, 0x40800000],
    ),
    (
        "norm grad big seed signed p1.000000",
        &[0x3fc00000, 0x3fc00000, 0x3fc00000, 0x3fc00000],
    ),
    (
        "norm grad big seed signed p2.000000",
        &[0x00000000, 0x00000000, 0x00000000, 0x00000000],
    ),
    (
        "norm grad big seed signed p3.000000",
        &[0xffc00000, 0xffc00000, 0x00000000, 0x00000000],
    ),
    (
        "norm grad big seed signed p0.500000",
        &[0x40400000, 0x40400000, 0x592a87bf, 0x58f12a8b],
    ),
    (
        "softmax grad big seed inf",
        &[0xffc00000, 0xff800000, 0xffc00000, 0xffc00000],
    ),
    (
        "log_softmax grad big seed inf",
        &[0xffc00000, 0xff800000, 0xffc00000, 0xffc00000],
    ),
    (
        "norm grad big seed inf p1.000000",
        &[0x7f800000, 0x7f800000, 0x7f800000, 0x7f800000],
    ),
    (
        "norm grad big seed inf p2.000000",
        &[0xffc00000, 0xffc00000, 0xffc00000, 0xffc00000],
    ),
    (
        "norm grad big seed inf p3.000000",
        &[0xffc00000, 0xffc00000, 0xffc00000, 0xffc00000],
    ),
    (
        "norm grad big seed inf p0.500000",
        &[0x7f800000, 0x7f800000, 0x7f800000, 0x7f800000],
    ),
    (
        "softmax grad big seed nan",
        &[0x7fc00000, 0x7fc00000, 0x7fc00000, 0x7fc00000],
    ),
    (
        "log_softmax grad big seed nan",
        &[0x7fc00000, 0x7fc00000, 0x7fc00000, 0x7fc00000],
    ),
    (
        "norm grad big seed nan p1.000000",
        &[0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000],
    ),
    (
        "norm grad big seed nan p2.000000",
        &[0x00000000, 0x00000000, 0x00000000, 0x00000000],
    ),
    (
        "norm grad big seed nan p3.000000",
        &[0xffc00000, 0xffc00000, 0x00000000, 0x00000000],
    ),
    (
        "norm grad big seed nan p0.500000",
        &[0x40000000, 0x40000000, 0x58e35fa9, 0x58a0c708],
    ),
    (
        "softmax grad big seed negzero",
        &[0x00000000, 0x00000000, 0x00000000, 0x00000000],
    ),
    (
        "log_softmax grad big seed negzero",
        &[0x00000000, 0x00000000, 0x00000000, 0x00000000],
    ),
    (
        "norm grad big seed negzero p1.000000",
        &[0x80000000, 0x80000000, 0x80000000, 0x80000000],
    ),
    (
        "norm grad big seed negzero p2.000000",
        &[0x80000000, 0x80000000, 0x80000000, 0x80000000],
    ),
    (
        "norm grad big seed negzero p3.000000",
        &[0xffc00000, 0xffc00000, 0x80000000, 0x80000000],
    ),
    (
        "norm grad big seed negzero p0.500000",
        &[0x80000000, 0x80000000, 0x80000000, 0x80000000],
    ),
    (
        "softmax grad big seed cancel",
        &[0x4bbebc20, 0xcbbebc20, 0x80000000, 0x80000000],
    ),
    (
        "log_softmax grad big seed cancel",
        &[0x4cbebc20, 0x3f800000, 0xccbebc20, 0x00000000],
    ),
    (
        "norm grad big seed cancel p1.000000",
        &[0x4cbebc20, 0x4cbebc20, 0x4cbebc20, 0x4cbebc20],
    ),
    (
        "norm grad big seed cancel p2.000000",
        &[0x00000000, 0x00000000, 0x00000000, 0x00000000],
    ),
    (
        "norm grad big seed cancel p3.000000",
        &[0xffc00000, 0xffc00000, 0x00000000, 0x00000000],
    ),
    (
        "norm grad big seed cancel p0.500000",
        &[0x4d3ebc20, 0x4d3ebc20, 0x66296816, 0x65ef93bd],
    ),
    (
        "softmax grad inf seed signed",
        &[0xffc00000, 0xffc00000, 0xffc00000, 0xffc00000],
    ),
    (
        "log_softmax grad inf seed signed",
        &[0x7fc00000, 0xffc00000, 0x7fc00000, 0x7fc00000],
    ),
    (
        "norm grad inf seed signed p1.000000",
        &[0x3fc00000, 0x3fc00000, 0x3fc00000, 0x3fc00000],
    ),
    (
        "norm grad inf seed signed p2.000000",
        &[0x00000000, 0xffc00000, 0x00000000, 0x00000000],
    ),
    (
        "norm grad inf seed signed p3.000000",
        &[0x00000000, 0xffc00000, 0x00000000, 0x00000000],
    ),
    (
        "norm grad inf seed signed p0.500000",
        &[0x7f800000, 0xffc00000, 0x7f800000, 0x7f800000],
    ),
    (
        "softmax grad inf seed inf",
        &[0xffc00000, 0xffc00000, 0xffc00000, 0xffc00000],
    ),
    (
        "log_softmax grad inf seed inf",
        &[0x7fc00000, 0xffc00000, 0x7fc00000, 0x7fc00000],
    ),
    (
        "norm grad inf seed inf p1.000000",
        &[0x7f800000, 0x7f800000, 0x7f800000, 0x7f800000],
    ),
    (
        "norm grad inf seed inf p2.000000",
        &[0xffc00000, 0xffc00000, 0xffc00000, 0xffc00000],
    ),
    (
        "norm grad inf seed inf p3.000000",
        &[0xffc00000, 0xffc00000, 0xffc00000, 0xffc00000],
    ),
    (
        "norm grad inf seed inf p0.500000",
        &[0x7f800000, 0xffc00000, 0x7f800000, 0x7f800000],
    ),
    (
        "softmax grad inf seed nan",
        &[0xffc00000, 0x7fc00000, 0xffc00000, 0xffc00000],
    ),
    (
        "log_softmax grad inf seed nan",
        &[0x7fc00000, 0xffc00000, 0x7fc00000, 0x7fc00000],
    ),
    (
        "norm grad inf seed nan p1.000000",
        &[0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000],
    ),
    (
        "norm grad inf seed nan p2.000000",
        &[0x00000000, 0xffc00000, 0x00000000, 0x00000000],
    ),
    (
        "norm grad inf seed nan p3.000000",
        &[0x00000000, 0xffc00000, 0x00000000, 0x00000000],
    ),
    (
        "norm grad inf seed nan p0.500000",
        &[0x7f800000, 0xffc00000, 0x7f800000, 0x7f800000],
    ),
    (
        "softmax grad inf seed negzero",
        &[0xffc00000, 0xffc00000, 0xffc00000, 0xffc00000],
    ),
    (
        "log_softmax grad inf seed negzero",
        &[0x7fc00000, 0xffc00000, 0x7fc00000, 0x7fc00000],
    ),
    (
        "norm grad inf seed negzero p1.000000",
        &[0x80000000, 0x80000000, 0x80000000, 0x80000000],
    ),
    (
        "norm grad inf seed negzero p2.000000",
        &[0x80000000, 0xffc00000, 0x80000000, 0x80000000],
    ),
    (
        "norm grad inf seed negzero p3.000000",
        &[0x80000000, 0xffc00000, 0x80000000, 0x80000000],
    ),
    (
        "norm grad inf seed negzero p0.500000",
        &[0xffc00000, 0xffc00000, 0xffc00000, 0xffc00000],
    ),
    (
        "softmax grad inf seed cancel",
        &[0xffc00000, 0xffc00000, 0xffc00000, 0xffc00000],
    ),
    (
        "log_softmax grad inf seed cancel",
        &[0x7fc00000, 0xffc00000, 0x7fc00000, 0x7fc00000],
    ),
    (
        "norm grad inf seed cancel p1.000000",
        &[0x4cbebc20, 0x4cbebc20, 0x4cbebc20, 0x4cbebc20],
    ),
    (
        "norm grad inf seed cancel p2.000000",
        &[0x00000000, 0xffc00000, 0x00000000, 0x00000000],
    ),
    (
        "norm grad inf seed cancel p3.000000",
        &[0x00000000, 0xffc00000, 0x00000000, 0x00000000],
    ),
    (
        "norm grad inf seed cancel p0.500000",
        &[0x7f800000, 0xffc00000, 0x7f800000, 0x7f800000],
    ),
    (
        "softmax grad ninf seed signed",
        &[0xbe02c301, 0x80000000, 0xbf178326, 0x3f3833e8],
    ),
    (
        "log_softmax grad ninf seed signed",
        &[0x3f91e783, 0xc0000000, 0xbef53436, 0x3fab6588],
    ),
    (
        "norm grad ninf seed signed p1.000000",
        &[0x3fc00000, 0xbfc00000, 0x3fc00000, 0x3fc00000],
    ),
    (
        "norm grad ninf seed signed p2.000000",
        &[0x00000000, 0xffc00000, 0x00000000, 0x00000000],
    ),
    (
        "norm grad ninf seed signed p3.000000",
        &[0x00000000, 0xffc00000, 0x00000000, 0x00000000],
    ),
    (
        "norm grad ninf seed signed p0.500000",
        &[0x7f800000, 0xffc00000, 0x7f800000, 0x7f800000],
    ),
    (
        "softmax grad ninf seed inf",
        &[0xffc00000, 0xffc00000, 0xff800000, 0xff800000],
    ),
    (
        "log_softmax grad ninf seed inf",
        &[0xffc00000, 0xffc00000, 0xff800000, 0xff800000],
    ),
    (
        "norm grad ninf seed inf p1.000000",
        &[0x7f800000, 0xff800000, 0x7f800000, 0x7f800000],
    ),
    (
        "norm grad ninf seed inf p2.000000",
        &[0xffc00000, 0xffc00000, 0xffc00000, 0xffc00000],
    ),
    (
        "norm grad ninf seed inf p3.000000",
        &[0xffc00000, 0xffc00000, 0xffc00000, 0xffc00000],
    ),
    (
        "norm grad ninf seed inf p0.500000",
        &[0x7f800000, 0xffc00000, 0x7f800000, 0x7f800000],
    ),
    (
        "softmax grad ninf seed nan",
        &[0x7fc00000, 0x7fc00000, 0x7fc00000, 0x7fc00000],
    ),
    (
        "log_softmax grad ninf seed nan",
        &[0x7fc00000, 0x7fc00000, 0x7fc00000, 0x7fc00000],
    ),
    (
        "norm grad ninf seed nan p1.000000",
        &[0x3f800000, 0xbf800000, 0x3f800000, 0x3f800000],
    ),
    (
        "norm grad ninf seed nan p2.000000",
        &[0x00000000, 0xffc00000, 0x00000000, 0x00000000],
    ),
    (
        "norm grad ninf seed nan p3.000000",
        &[0x00000000, 0xffc00000, 0x00000000, 0x00000000],
    ),
    (
        "norm grad ninf seed nan p0.500000",
        &[0x7f800000, 0xffc00000, 0x7f800000, 0x7f800000],
    ),
    (
        "softmax grad ninf seed negzero",
        &[0x00000000, 0x00000000, 0x00000000, 0x00000000],
    ),
    (
        "log_softmax grad ninf seed negzero",
        &[0x00000000, 0x00000000, 0x00000000, 0x00000000],
    ),
    (
        "norm grad ninf seed negzero p1.000000",
        &[0x80000000, 0x00000000, 0x80000000, 0x80000000],
    ),
    (
        "norm grad ninf seed negzero p2.000000",
        &[0x80000000, 0xffc00000, 0x80000000, 0x80000000],
    ),
    (
        "norm grad ninf seed negzero p3.000000",
        &[0x80000000, 0xffc00000, 0x80000000, 0x80000000],
    ),
    (
        "norm grad ninf seed negzero p0.500000",
        &[0xffc00000, 0xffc00000, 0xffc00000, 0xffc00000],
    ),
    (
        "softmax grad ninf seed cancel",
        &[0x4b1ea0a4, 0x00000000, 0xcb9dd432, 0x4b1d07c2],
    ),
    (
        "log_softmax grad ninf seed cancel",
        &[0x4cbebc20, 0x3f800000, 0xccbebc20, 0x00000000],
    ),
    (
        "norm grad ninf seed cancel p1.000000",
        &[0x4cbebc20, 0xccbebc20, 0x4cbebc20, 0x4cbebc20],
    ),
    (
        "norm grad ninf seed cancel p2.000000",
        &[0x00000000, 0xffc00000, 0x00000000, 0x00000000],
    ),
    (
        "norm grad ninf seed cancel p3.000000",
        &[0x00000000, 0xffc00000, 0x00000000, 0x00000000],
    ),
    (
        "norm grad ninf seed cancel p0.500000",
        &[0x7f800000, 0xffc00000, 0x7f800000, 0x7f800000],
    ),
    (
        "softmax grad allinf seed signed",
        &[0xffc00000, 0xffc00000, 0xffc00000, 0xffc00000],
    ),
    (
        "log_softmax grad allinf seed signed",
        &[0xffc00000, 0xffc00000, 0xffc00000, 0xffc00000],
    ),
    (
        "norm grad allinf seed signed p1.000000",
        &[0x3fc00000, 0x3fc00000, 0x3fc00000, 0x3fc00000],
    ),
    (
        "norm grad allinf seed signed p2.000000",
        &[0xffc00000, 0xffc00000, 0xffc00000, 0xffc00000],
    ),
    (
        "norm grad allinf seed signed p3.000000",
        &[0xffc00000, 0xffc00000, 0xffc00000, 0xffc00000],
    ),
    (
        "norm grad allinf seed signed p0.500000",
        &[0xffc00000, 0xffc00000, 0xffc00000, 0xffc00000],
    ),
    (
        "softmax grad allinf seed inf",
        &[0xffc00000, 0xffc00000, 0xffc00000, 0xffc00000],
    ),
    (
        "log_softmax grad allinf seed inf",
        &[0xffc00000, 0xffc00000, 0xffc00000, 0xffc00000],
    ),
    (
        "norm grad allinf seed inf p1.000000",
        &[0x7f800000, 0x7f800000, 0x7f800000, 0x7f800000],
    ),
    (
        "norm grad allinf seed inf p2.000000",
        &[0xffc00000, 0xffc00000, 0xffc00000, 0xffc00000],
    ),
    (
        "norm grad allinf seed inf p3.000000",
        &[0xffc00000, 0xffc00000, 0xffc00000, 0xffc00000],
    ),
    (
        "norm grad allinf seed inf p0.500000",
        &[0xffc00000, 0xffc00000, 0xffc00000, 0xffc00000],
    ),
    (
        "softmax grad allinf seed nan",
        &[0xffc00000, 0x7fc00000, 0xffc00000, 0xffc00000],
    ),
    (
        "log_softmax grad allinf seed nan",
        &[0xffc00000, 0xffc00000, 0xffc00000, 0xffc00000],
    ),
    (
        "norm grad allinf seed nan p1.000000",
        &[0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000],
    ),
    (
        "norm grad allinf seed nan p2.000000",
        &[0xffc00000, 0xffc00000, 0xffc00000, 0xffc00000],
    ),
    (
        "norm grad allinf seed nan p3.000000",
        &[0xffc00000, 0xffc00000, 0xffc00000, 0xffc00000],
    ),
    (
        "norm grad allinf seed nan p0.500000",
        &[0xffc00000, 0xffc00000, 0xffc00000, 0xffc00000],
    ),
    (
        "softmax grad allinf seed negzero",
        &[0xffc00000, 0xffc00000, 0xffc00000, 0xffc00000],
    ),
    (
        "log_softmax grad allinf seed negzero",
        &[0xffc00000, 0xffc00000, 0xffc00000, 0xffc00000],
    ),
    (
        "norm grad allinf seed negzero p1.000000",
        &[0x80000000, 0x80000000, 0x80000000, 0x80000000],
    ),
    (
        "norm grad allinf seed negzero p2.000000",
        &[0xffc00000, 0xffc00000, 0xffc00000, 0xffc00000],
    ),
    (
        "norm grad allinf seed negzero p3.000000",
        &[0xffc00000, 0xffc00000, 0xffc00000, 0xffc00000],
    ),
    (
        "norm grad allinf seed negzero p0.500000",
        &[0xffc00000, 0xffc00000, 0xffc00000, 0xffc00000],
    ),
    (
        "softmax grad allinf seed cancel",
        &[0xffc00000, 0xffc00000, 0xffc00000, 0xffc00000],
    ),
    (
        "log_softmax grad allinf seed cancel",
        &[0xffc00000, 0xffc00000, 0xffc00000, 0xffc00000],
    ),
    (
        "norm grad allinf seed cancel p1.000000",
        &[0x4cbebc20, 0x4cbebc20, 0x4cbebc20, 0x4cbebc20],
    ),
    (
        "norm grad allinf seed cancel p2.000000",
        &[0xffc00000, 0xffc00000, 0xffc00000, 0xffc00000],
    ),
    (
        "norm grad allinf seed cancel p3.000000",
        &[0xffc00000, 0xffc00000, 0xffc00000, 0xffc00000],
    ),
    (
        "norm grad allinf seed cancel p0.500000",
        &[0xffc00000, 0xffc00000, 0xffc00000, 0xffc00000],
    ),
    (
        "softmax grad allninf seed signed",
        &[0xffc00000, 0xffc00000, 0xffc00000, 0xffc00000],
    ),
    (
        "log_softmax grad allninf seed signed",
        &[0xffc00000, 0xffc00000, 0xffc00000, 0xffc00000],
    ),
    (
        "norm grad allninf seed signed p1.000000",
        &[0xbfc00000, 0xbfc00000, 0xbfc00000, 0xbfc00000],
    ),
    (
        "norm grad allninf seed signed p2.000000",
        &[0xffc00000, 0xffc00000, 0xffc00000, 0xffc00000],
    ),
    (
        "norm grad allninf seed signed p3.000000",
        &[0xffc00000, 0xffc00000, 0xffc00000, 0xffc00000],
    ),
    (
        "norm grad allninf seed signed p0.500000",
        &[0xffc00000, 0xffc00000, 0xffc00000, 0xffc00000],
    ),
    (
        "softmax grad allninf seed inf",
        &[0xffc00000, 0xffc00000, 0xffc00000, 0xffc00000],
    ),
    (
        "log_softmax grad allninf seed inf",
        &[0xffc00000, 0xffc00000, 0xffc00000, 0xffc00000],
    ),
    (
        "norm grad allninf seed inf p1.000000",
        &[0xff800000, 0xff800000, 0xff800000, 0xff800000],
    ),
    (
        "norm grad allninf seed inf p2.000000",
        &[0xffc00000, 0xffc00000, 0xffc00000, 0xffc00000],
    ),
    (
        "norm grad allninf seed inf p3.000000",
        &[0xffc00000, 0xffc00000, 0xffc00000, 0xffc00000],
    ),
    (
        "norm grad allninf seed inf p0.500000",
        &[0xffc00000, 0xffc00000, 0xffc00000, 0xffc00000],
    ),
    (
        "softmax grad allninf seed nan",
        &[0xffc00000, 0x7fc00000, 0xffc00000, 0xffc00000],
    ),
    (
        "log_softmax grad allninf seed nan",
        &[0xffc00000, 0xffc00000, 0xffc00000, 0xffc00000],
    ),
    (
        "norm grad allninf seed nan p1.000000",
        &[0xbf800000, 0xbf800000, 0xbf800000, 0xbf800000],
    ),
    (
        "norm grad allninf seed nan p2.000000",
        &[0xffc00000, 0xffc00000, 0xffc00000, 0xffc00000],
    ),
    (
        "norm grad allninf seed nan p3.000000",
        &[0xffc00000, 0xffc00000, 0xffc00000, 0xffc00000],
    ),
    (
        "norm grad allninf seed nan p0.500000",
        &[0xffc00000, 0xffc00000, 0xffc00000, 0xffc00000],
    ),
    (
        "softmax grad allninf seed negzero",
        &[0xffc00000, 0xffc00000, 0xffc00000, 0xffc00000],
    ),
    (
        "log_softmax grad allninf seed negzero",
        &[0xffc00000, 0xffc00000, 0xffc00000, 0xffc00000],
    ),
    (
        "norm grad allninf seed negzero p1.000000",
        &[0x00000000, 0x00000000, 0x00000000, 0x00000000],
    ),
    (
        "norm grad allninf seed negzero p2.000000",
        &[0xffc00000, 0xffc00000, 0xffc00000, 0xffc00000],
    ),
    (
        "norm grad allninf seed negzero p3.000000",
        &[0xffc00000, 0xffc00000, 0xffc00000, 0xffc00000],
    ),
    (
        "norm grad allninf seed negzero p0.500000",
        &[0xffc00000, 0xffc00000, 0xffc00000, 0xffc00000],
    ),
    (
        "softmax grad allninf seed cancel",
        &[0xffc00000, 0xffc00000, 0xffc00000, 0xffc00000],
    ),
    (
        "log_softmax grad allninf seed cancel",
        &[0xffc00000, 0xffc00000, 0xffc00000, 0xffc00000],
    ),
    (
        "norm grad allninf seed cancel p1.000000",
        &[0xccbebc20, 0xccbebc20, 0xccbebc20, 0xccbebc20],
    ),
    (
        "norm grad allninf seed cancel p2.000000",
        &[0xffc00000, 0xffc00000, 0xffc00000, 0xffc00000],
    ),
    (
        "norm grad allninf seed cancel p3.000000",
        &[0xffc00000, 0xffc00000, 0xffc00000, 0xffc00000],
    ),
    (
        "norm grad allninf seed cancel p0.500000",
        &[0xffc00000, 0xffc00000, 0xffc00000, 0xffc00000],
    ),
    (
        "softmax grad nan seed signed",
        &[0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff],
    ),
    (
        "log_softmax grad nan seed signed",
        &[0xffffffff, 0x7fc00000, 0xffffffff, 0xffffffff],
    ),
    (
        "norm grad nan seed signed p1.000000",
        &[0x3fc00000, 0x00000000, 0x3fc00000, 0x3fc00000],
    ),
    (
        "norm grad nan seed signed p2.000000",
        &[0x7fc00000, 0x7fc00000, 0x7fc00000, 0x7fc00000],
    ),
    (
        "norm grad nan seed signed p3.000000",
        &[0x7fc00000, 0x7fc00000, 0x7fc00000, 0x7fc00000],
    ),
    (
        "norm grad nan seed signed p0.500000",
        &[0x7fc00000, 0x7fc00000, 0x7fc00000, 0x7fc00000],
    ),
    (
        "softmax grad nan seed inf",
        &[0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff],
    ),
    (
        "log_softmax grad nan seed inf",
        &[0xffffffff, 0x7fc00000, 0xffffffff, 0xffffffff],
    ),
    (
        "norm grad nan seed inf p1.000000",
        &[0x7f800000, 0xffc00000, 0x7f800000, 0x7f800000],
    ),
    (
        "norm grad nan seed inf p2.000000",
        &[0x7fc00000, 0x7fc00000, 0x7fc00000, 0x7fc00000],
    ),
    (
        "norm grad nan seed inf p3.000000",
        &[0x7fc00000, 0x7fc00000, 0x7fc00000, 0x7fc00000],
    ),
    (
        "norm grad nan seed inf p0.500000",
        &[0x7fc00000, 0x7fc00000, 0x7fc00000, 0x7fc00000],
    ),
    (
        "softmax grad nan seed nan",
        &[0xffffffff, 0x7fc00000, 0xffffffff, 0xffffffff],
    ),
    (
        "log_softmax grad nan seed nan",
        &[0xffffffff, 0x7fc00000, 0xffffffff, 0xffffffff],
    ),
    (
        "norm grad nan seed nan p1.000000",
        &[0x3f800000, 0x00000000, 0x3f800000, 0x3f800000],
    ),
    (
        "norm grad nan seed nan p2.000000",
        &[0x7fc00000, 0x7fc00000, 0x7fc00000, 0x7fc00000],
    ),
    (
        "norm grad nan seed nan p3.000000",
        &[0x7fc00000, 0x7fc00000, 0x7fc00000, 0x7fc00000],
    ),
    (
        "norm grad nan seed nan p0.500000",
        &[0x7fc00000, 0x7fc00000, 0x7fc00000, 0x7fc00000],
    ),
    (
        "softmax grad nan seed negzero",
        &[0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff],
    ),
    (
        "log_softmax grad nan seed negzero",
        &[0xffffffff, 0x7fc00000, 0xffffffff, 0xffffffff],
    ),
    (
        "norm grad nan seed negzero p1.000000",
        &[0x80000000, 0x80000000, 0x80000000, 0x80000000],
    ),
    (
        "norm grad nan seed negzero p2.000000",
        &[0x7fc00000, 0x7fc00000, 0x7fc00000, 0x7fc00000],
    ),
    (
        "norm grad nan seed negzero p3.000000",
        &[0x7fc00000, 0x7fc00000, 0x7fc00000, 0x7fc00000],
    ),
    (
        "norm grad nan seed negzero p0.500000",
        &[0x7fc00000, 0x7fc00000, 0x7fc00000, 0x7fc00000],
    ),
    (
        "softmax grad nan seed cancel",
        &[0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff],
    ),
    (
        "log_softmax grad nan seed cancel",
        &[0xffffffff, 0x7fc00000, 0xffffffff, 0xffffffff],
    ),
    (
        "norm grad nan seed cancel p1.000000",
        &[0x4cbebc20, 0x00000000, 0x4cbebc20, 0x4cbebc20],
    ),
    (
        "norm grad nan seed cancel p2.000000",
        &[0x7fc00000, 0x7fc00000, 0x7fc00000, 0x7fc00000],
    ),
    (
        "norm grad nan seed cancel p3.000000",
        &[0x7fc00000, 0x7fc00000, 0x7fc00000, 0x7fc00000],
    ),
    (
        "norm grad nan seed cancel p0.500000",
        &[0x7fc00000, 0x7fc00000, 0x7fc00000, 0x7fc00000],
    ),
    (
        "softmax grad hi seed signed",
        &[0xbd0c3a54, 0xbecbcf5b, 0xbefacd8e, 0x3f6c1218],
    ),
    (
        "log_softmax grad hi seed signed",
        &[0x3faf9604, 0xc0164f17, 0xbee522d0, 0x3fb650de],
    ),
    (
        "norm grad hi seed signed p1.000000",
        &[0x3fc00000, 0x3fc00000, 0x3fc00000, 0x3fc00000],
    ),
    (
        "norm grad hi seed signed p2.000000",
        &[0x3f3cc474, 0x3f3ee998, 0x3f410ebd, 0x3f4333e1],
    ),
    (
        "norm grad hi seed signed p3.000000",
        &[0x3f13477b, 0x3f16a53f, 0x3f1a0cc0, 0x3f1d7dfd],
    ),
    (
        "norm grad hi seed signed p0.500000",
        &[0x40c1a02b, 0x40c088e8, 0x40bf7651, 0x40be6842],
    ),
    (
        "softmax grad hi seed inf",
        &[0xffc00000, 0xff800000, 0xff800000, 0xff800000],
    ),
    (
        "log_softmax grad hi seed inf",
        &[0xffc00000, 0xff800000, 0xff800000, 0xff800000],
    ),
    (
        "norm grad hi seed inf p1.000000",
        &[0x7f800000, 0x7f800000, 0x7f800000, 0x7f800000],
    ),
    (
        "norm grad hi seed inf p2.000000",
        &[0x7f800000, 0x7f800000, 0x7f800000, 0x7f800000],
    ),
    (
        "norm grad hi seed inf p3.000000",
        &[0x7f800000, 0x7f800000, 0x7f800000, 0x7f800000],
    ),
    (
        "norm grad hi seed inf p0.500000",
        &[0x7f800000, 0x7f800000, 0x7f800000, 0x7f800000],
    ),
    (
        "softmax grad hi seed nan",
        &[0x7fc00000, 0x7fc00000, 0x7fc00000, 0x7fc00000],
    ),
    (
        "log_softmax grad hi seed nan",
        &[0x7fc00000, 0x7fc00000, 0x7fc00000, 0x7fc00000],
    ),
    (
        "norm grad hi seed nan p1.000000",
        &[0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000],
    ),
    (
        "norm grad hi seed nan p2.000000",
        &[0x3efbb09b, 0x3efe8ccb, 0x3f00b47e, 0x3f022296],
    ),
    (
        "norm grad hi seed nan p3.000000",
        &[0x3ec45f4e, 0x3ec8dc54, 0x3ecd6655, 0x3ed1fd52],
    ),
    (
        "norm grad hi seed nan p0.500000",
        &[0x40811572, 0x40805b46, 0x407f486c, 0x407de058],
    ),
    (
        "softmax grad hi seed negzero",
        &[0x00000000, 0x00000000, 0x00000000, 0x00000000],
    ),
    (
        "log_softmax grad hi seed negzero",
        &[0x00000000, 0x00000000, 0x00000000, 0x00000000],
    ),
    (
        "norm grad hi seed negzero p1.000000",
        &[0x80000000, 0x80000000, 0x80000000, 0x80000000],
    ),
    (
        "norm grad hi seed negzero p2.000000",
        &[0x80000000, 0x80000000, 0x80000000, 0x80000000],
    ),
    (
        "norm grad hi seed negzero p3.000000",
        &[0x80000000, 0x80000000, 0x80000000, 0x80000000],
    ),
    (
        "norm grad hi seed negzero p0.500000",
        &[0x80000000, 0x80000000, 0x80000000, 0x80000000],
    ),
    (
        "softmax grad hi seed cancel",
        &[0x4a6bbf89, 0x49d9e2f8, 0xcb8fb5be, 0x4b493f3d],
    ),
    (
        "log_softmax grad hi seed cancel",
        &[0x4cbebc20, 0x3f800000, 0xccbebc20, 0x00000000],
    ),
    (
        "norm grad hi seed cancel p1.000000",
        &[0x4cbebc20, 0x4cbebc20, 0x4cbebc20, 0x4cbebc20],
    ),
    (
        "norm grad hi seed cancel p2.000000",
        &[0x4c3b8608, 0x4c3da78e, 0x4c3fc914, 0x4c41ea9a],
    ),
    (
        "norm grad hi seed cancel p3.000000",
        &[0x4c124f0b, 0x4c15a721, 0x4c1908e4, 0x4c1c7453],
    ),
    (
        "norm grad hi seed cancel p0.500000",
        &[0x4dc0598d, 0x4dbf4422, 0x4dbe335a, 0x4dbd2712],
    ),
    (
        "softmax grad zeros seed signed",
        &[0x3e000000, 0xbf400000, 0xbe000000, 0x3f400000],
    ),
    (
        "log_softmax grad zeros seed signed",
        &[0x3f000000, 0xc0400000, 0xbf000000, 0x40400000],
    ),
    (
        "norm grad zeros seed signed p1.000000",
        &[0x00000000, 0x00000000, 0x00000000, 0x00000000],
    ),
    (
        "norm grad zeros seed signed p2.000000",
        &[0x00000000, 0x00000000, 0x00000000, 0x00000000],
    ),
    (
        "norm grad zeros seed signed p3.000000",
        &[0x00000000, 0x00000000, 0x00000000, 0x00000000],
    ),
    (
        "norm grad zeros seed signed p0.500000",
        &[0x00000000, 0x00000000, 0x00000000, 0x00000000],
    ),
    (
        "softmax grad zeros seed inf",
        &[0xffc00000, 0xff800000, 0xff800000, 0xff800000],
    ),
    (
        "log_softmax grad zeros seed inf",
        &[0xffc00000, 0xff800000, 0xff800000, 0xff800000],
    ),
    (
        "norm grad zeros seed inf p1.000000",
        &[0xffc00000, 0xffc00000, 0xffc00000, 0xffc00000],
    ),
    (
        "norm grad zeros seed inf p2.000000",
        &[0xffc00000, 0xffc00000, 0xffc00000, 0xffc00000],
    ),
    (
        "norm grad zeros seed inf p3.000000",
        &[0x00000000, 0x00000000, 0x00000000, 0x00000000],
    ),
    (
        "norm grad zeros seed inf p0.500000",
        &[0xffc00000, 0xffc00000, 0xffc00000, 0xffc00000],
    ),
    (
        "softmax grad zeros seed nan",
        &[0x7fc00000, 0x7fc00000, 0x7fc00000, 0x7fc00000],
    ),
    (
        "log_softmax grad zeros seed nan",
        &[0x7fc00000, 0x7fc00000, 0x7fc00000, 0x7fc00000],
    ),
    (
        "norm grad zeros seed nan p1.000000",
        &[0x00000000, 0x00000000, 0x00000000, 0x00000000],
    ),
    (
        "norm grad zeros seed nan p2.000000",
        &[0x00000000, 0x00000000, 0x00000000, 0x00000000],
    ),
    (
        "norm grad zeros seed nan p3.000000",
        &[0x00000000, 0x00000000, 0x00000000, 0x00000000],
    ),
    (
        "norm grad zeros seed nan p0.500000",
        &[0x00000000, 0x00000000, 0x00000000, 0x00000000],
    ),
    (
        "softmax grad zeros seed negzero",
        &[0x00000000, 0x00000000, 0x00000000, 0x00000000],
    ),
    (
        "log_softmax grad zeros seed negzero",
        &[0x00000000, 0x00000000, 0x00000000, 0x00000000],
    ),
    (
        "norm grad zeros seed negzero p1.000000",
        &[0x80000000, 0x80000000, 0x80000000, 0x80000000],
    ),
    (
        "norm grad zeros seed negzero p2.000000",
        &[0x80000000, 0x80000000, 0x80000000, 0x80000000],
    ),
    (
        "norm grad zeros seed negzero p3.000000",
        &[0x00000000, 0x00000000, 0x00000000, 0x00000000],
    ),
    (
        "norm grad zeros seed negzero p0.500000",
        &[0x80000000, 0x80000000, 0x80000000, 0x80000000],
    ),
    (
        "softmax grad zeros seed cancel",
        &[0x4bbebc20, 0x3e800000, 0xcbbebc20, 0x00000000],
    ),
    (
        "log_softmax grad zeros seed cancel",
        &[0x4cbebc20, 0x3f800000, 0xccbebc20, 0x00000000],
    ),
    (
        "norm grad zeros seed cancel p1.000000",
        &[0x00000000, 0x00000000, 0x00000000, 0x00000000],
    ),
    (
        "norm grad zeros seed cancel p2.000000",
        &[0x00000000, 0x00000000, 0x00000000, 0x00000000],
    ),
    (
        "norm grad zeros seed cancel p3.000000",
        &[0x00000000, 0x00000000, 0x00000000, 0x00000000],
    ),
    (
        "norm grad zeros seed cancel p0.500000",
        &[0x00000000, 0x00000000, 0x00000000, 0x00000000],
    ),
    (
        "softmax grad deep seed signed",
        &[0x3e000000, 0xbf400000, 0xbe000000, 0x3f400000],
    ),
    (
        "log_softmax grad deep seed signed",
        &[0x3f000000, 0xc0400000, 0xbf000000, 0x40400000],
    ),
    (
        "norm grad deep seed signed p1.000000",
        &[0xbfc00000, 0xbfc00000, 0xbfc00000, 0xbfc00000],
    ),
    (
        "norm grad deep seed signed p2.000000",
        &[0xbf400000, 0xbf400000, 0xbf400000, 0xbf400000],
    ),
    (
        "norm grad deep seed signed p3.000000",
        &[0xbf1863f5, 0xbf1863f5, 0xbf1863f5, 0xbf1863f5],
    ),
    (
        "norm grad deep seed signed p0.500000",
        &[0xc0c00000, 0xc0c00000, 0xc0c00000, 0xc0c00000],
    ),
    (
        "softmax grad deep seed inf",
        &[0xffc00000, 0xff800000, 0xff800000, 0xff800000],
    ),
    (
        "log_softmax grad deep seed inf",
        &[0xffc00000, 0xff800000, 0xff800000, 0xff800000],
    ),
    (
        "norm grad deep seed inf p1.000000",
        &[0xff800000, 0xff800000, 0xff800000, 0xff800000],
    ),
    (
        "norm grad deep seed inf p2.000000",
        &[0xff800000, 0xff800000, 0xff800000, 0xff800000],
    ),
    (
        "norm grad deep seed inf p3.000000",
        &[0xff800000, 0xff800000, 0xff800000, 0xff800000],
    ),
    (
        "norm grad deep seed inf p0.500000",
        &[0xff800000, 0xff800000, 0xff800000, 0xff800000],
    ),
    (
        "softmax grad deep seed nan",
        &[0x7fc00000, 0x7fc00000, 0x7fc00000, 0x7fc00000],
    ),
    (
        "log_softmax grad deep seed nan",
        &[0x7fc00000, 0x7fc00000, 0x7fc00000, 0x7fc00000],
    ),
    (
        "norm grad deep seed nan p1.000000",
        &[0xbf800000, 0xbf800000, 0xbf800000, 0xbf800000],
    ),
    (
        "norm grad deep seed nan p2.000000",
        &[0xbf000000, 0xbf000000, 0xbf000000, 0xbf000000],
    ),
    (
        "norm grad deep seed nan p3.000000",
        &[0xbecb2ff0, 0xbecb2ff0, 0xbecb2ff0, 0xbecb2ff0],
    ),
    (
        "norm grad deep seed nan p0.500000",
        &[0xc0800000, 0xc0800000, 0xc0800000, 0xc0800000],
    ),
    (
        "softmax grad deep seed negzero",
        &[0x00000000, 0x00000000, 0x00000000, 0x00000000],
    ),
    (
        "log_softmax grad deep seed negzero",
        &[0x00000000, 0x00000000, 0x00000000, 0x00000000],
    ),
    (
        "norm grad deep seed negzero p1.000000",
        &[0x00000000, 0x00000000, 0x00000000, 0x00000000],
    ),
    (
        "norm grad deep seed negzero p2.000000",
        &[0x00000000, 0x00000000, 0x00000000, 0x00000000],
    ),
    (
        "norm grad deep seed negzero p3.000000",
        &[0x00000000, 0x00000000, 0x00000000, 0x00000000],
    ),
    (
        "norm grad deep seed negzero p0.500000",
        &[0x00000000, 0x00000000, 0x00000000, 0x00000000],
    ),
    (
        "softmax grad deep seed cancel",
        &[0x4bbebc20, 0x3e800000, 0xcbbebc20, 0x00000000],
    ),
    (
        "log_softmax grad deep seed cancel",
        &[0x4cbebc20, 0x3f800000, 0xccbebc20, 0x00000000],
    ),
    (
        "norm grad deep seed cancel p1.000000",
        &[0xccbebc20, 0xccbebc20, 0xccbebc20, 0xccbebc20],
    ),
    (
        "norm grad deep seed cancel p2.000000",
        &[0xcc3ebc20, 0xcc3ebc20, 0xcc3ebc20, 0xcc3ebc20],
    ),
    (
        "norm grad deep seed cancel p3.000000",
        &[0xcc1762e5, 0xcc1762e5, 0xcc1762e5, 0xcc1762e5],
    ),
    (
        "norm grad deep seed cancel p0.500000",
        &[0xcdbebc20, 0xcdbebc20, 0xcdbebc20, 0xcdbebc20],
    ),
    (
        "softmax grad ninfone seed signed",
        &[0x80000000, 0x80000000, 0x80000000, 0x00000000],
    ),
    (
        "log_softmax grad ninfone seed signed",
        &[0x3fc00000, 0xc0000000, 0x3f000000, 0x00000000],
    ),
    (
        "norm grad ninfone seed signed p1.000000",
        &[0xbfc00000, 0xbfc00000, 0xbfc00000, 0x00000000],
    ),
    (
        "norm grad ninfone seed signed p2.000000",
        &[0xffc00000, 0xffc00000, 0xffc00000, 0x00000000],
    ),
    (
        "norm grad ninfone seed signed p3.000000",
        &[0xffc00000, 0xffc00000, 0xffc00000, 0x00000000],
    ),
    (
        "norm grad ninfone seed signed p0.500000",
        &[0xffc00000, 0xffc00000, 0xffc00000, 0xffc00000],
    ),
    (
        "softmax grad ninfone seed inf",
        &[0xffc00000, 0xffc00000, 0xffc00000, 0xffc00000],
    ),
    (
        "log_softmax grad ninfone seed inf",
        &[0xffc00000, 0xffc00000, 0xffc00000, 0xff800000],
    ),
    (
        "norm grad ninfone seed inf p1.000000",
        &[0xff800000, 0xff800000, 0xff800000, 0xffc00000],
    ),
    (
        "norm grad ninfone seed inf p2.000000",
        &[0xffc00000, 0xffc00000, 0xffc00000, 0xffc00000],
    ),
    (
        "norm grad ninfone seed inf p3.000000",
        &[0xffc00000, 0xffc00000, 0xffc00000, 0xffc00000],
    ),
    (
        "norm grad ninfone seed inf p0.500000",
        &[0xffc00000, 0xffc00000, 0xffc00000, 0xffc00000],
    ),
    (
        "softmax grad ninfone seed nan",
        &[0x7fc00000, 0x7fc00000, 0x7fc00000, 0x7fc00000],
    ),
    (
        "log_softmax grad ninfone seed nan",
        &[0x7fc00000, 0x7fc00000, 0x7fc00000, 0x7fc00000],
    ),
    (
        "norm grad ninfone seed nan p1.000000",
        &[0xbf800000, 0xbf800000, 0xbf800000, 0x00000000],
    ),
    (
        "norm grad ninfone seed nan p2.000000",
        &[0xffc00000, 0xffc00000, 0xffc00000, 0x00000000],
    ),
    (
        "norm grad ninfone seed nan p3.000000",
        &[0xffc00000, 0xffc00000, 0xffc00000, 0x00000000],
    ),
    (
        "norm grad ninfone seed nan p0.500000",
        &[0xffc00000, 0xffc00000, 0xffc00000, 0xffc00000],
    ),
    (
        "softmax grad ninfone seed negzero",
        &[0x00000000, 0x00000000, 0x00000000, 0x00000000],
    ),
    (
        "log_softmax grad ninfone seed negzero",
        &[0x00000000, 0x00000000, 0x00000000, 0x00000000],
    ),
    (
        "norm grad ninfone seed negzero p1.000000",
        &[0x00000000, 0x00000000, 0x00000000, 0x80000000],
    ),
    (
        "norm grad ninfone seed negzero p2.000000",
        &[0xffc00000, 0xffc00000, 0xffc00000, 0x80000000],
    ),
    (
        "norm grad ninfone seed negzero p3.000000",
        &[0xffc00000, 0xffc00000, 0xffc00000, 0x80000000],
    ),
    (
        "norm grad ninfone seed negzero p0.500000",
        &[0xffc00000, 0xffc00000, 0xffc00000, 0xffc00000],
    ),
    (
        "softmax grad ninfone seed cancel",
        &[0x00000000, 0x00000000, 0x80000000, 0x00000000],
    ),
    (
        "log_softmax grad ninfone seed cancel",
        &[0x4cbebc20, 0x3f800000, 0xccbebc20, 0x00000000],
    ),
    (
        "norm grad ninfone seed cancel p1.000000",
        &[0xccbebc20, 0xccbebc20, 0xccbebc20, 0x00000000],
    ),
    (
        "norm grad ninfone seed cancel p2.000000",
        &[0xffc00000, 0xffc00000, 0xffc00000, 0x00000000],
    ),
    (
        "norm grad ninfone seed cancel p3.000000",
        &[0xffc00000, 0xffc00000, 0xffc00000, 0x00000000],
    ),
    (
        "norm grad ninfone seed cancel p0.500000",
        &[0xffc00000, 0xffc00000, 0xffc00000, 0xffc00000],
    ),
    (
        "logsumexp grad mix seed signed",
        &[
            0x3f96ba08, 0x3a8cbe5e, 0x3d7022ba, 0x3e8686d4, 0xbe8b40af, 0xbd78925e, 0xbf9c0594,
            0xbee596be,
        ],
    ),
    (
        "logsumexp grad keep mix seed signed",
        &[
            0x3ec8f80a, 0x39bba87d, 0x3ca01727, 0x3db35e70, 0x3f0b40af, 0x3df8925e, 0x401c0594,
            0x3f6596be,
        ],
    ),
    (
        "logsumexp grad mix seed inf",
        &[
            0x7f800000, 0x7f800000, 0x7f800000, 0x7f800000, 0x3e0b40af, 0x3cf8925e, 0x3f1c0594,
            0x3e6596be,
        ],
    ),
    (
        "logsumexp grad keep mix seed inf",
        &[
            0x3f48f80a, 0x3a3ba87d, 0x3d201727, 0x3e335e70, 0x3e0b40af, 0x3cf8925e, 0x3f1c0594,
            0x3e6596be,
        ],
    ),
    (
        "logsumexp grad mix seed nan",
        &[
            0x3f48f80a, 0x3a3ba87d, 0x3d201727, 0x3e335e70, 0x7fc00000, 0x7fc00000, 0x7fc00000,
            0x7fc00000,
        ],
    ),
    (
        "logsumexp grad keep mix seed nan",
        &[
            0x3f48f80a, 0x3a3ba87d, 0x3d201727, 0x3e335e70, 0x3e0b40af, 0x3cf8925e, 0x3f1c0594,
            0x3e6596be,
        ],
    ),
    (
        "logsumexp grad mix seed negzero",
        &[
            0x80000000, 0x80000000, 0x80000000, 0x80000000, 0x80000000, 0x80000000, 0x80000000,
            0x80000000,
        ],
    ),
    (
        "logsumexp grad keep mix seed negzero",
        &[
            0x80000000, 0x80000000, 0x80000000, 0x80000000, 0x80000000, 0x80000000, 0x80000000,
            0x80000000,
        ],
    ),
    (
        "logsumexp grad mix seed cancel",
        &[
            0x4c95bbc7, 0x478bd0f4, 0x4a6e8da8, 0x4b85a3e7, 0x3e0b40af, 0x3cf8925e, 0x3f1c0594,
            0x3e6596be,
        ],
    ),
    (
        "logsumexp grad keep mix seed cancel",
        &[
            0xcc95bbc7, 0xc78bd0f4, 0xca6e8da8, 0xcb85a3e7, 0x00000000, 0x00000000, 0x00000000,
            0x00000000,
        ],
    ),
    (
        "logsumexp grad big seed signed",
        &[
            0x3fc00000, 0x3fc00000, 0x00000000, 0x00000000, 0xbe8b40af, 0xbd78925e, 0xbf9c0594,
            0xbee596be,
        ],
    ),
    (
        "logsumexp grad keep big seed signed",
        &[
            0x3f000000, 0x3f000000, 0x00000000, 0x00000000, 0x3f0b40af, 0x3df8925e, 0x401c0594,
            0x3f6596be,
        ],
    ),
    (
        "logsumexp grad big seed inf",
        &[
            0x7f800000, 0x7f800000, 0xffc00000, 0xffc00000, 0x3e0b40af, 0x3cf8925e, 0x3f1c0594,
            0x3e6596be,
        ],
    ),
    (
        "logsumexp grad keep big seed inf",
        &[
            0x3f800000, 0x3f800000, 0x00000000, 0x00000000, 0x3e0b40af, 0x3cf8925e, 0x3f1c0594,
            0x3e6596be,
        ],
    ),
    (
        "logsumexp grad big seed nan",
        &[
            0x3f800000, 0x3f800000, 0x00000000, 0x00000000, 0x7fc00000, 0x7fc00000, 0x7fc00000,
            0x7fc00000,
        ],
    ),
    (
        "logsumexp grad keep big seed nan",
        &[
            0x3f800000, 0x3f800000, 0x00000000, 0x00000000, 0x3e0b40af, 0x3cf8925e, 0x3f1c0594,
            0x3e6596be,
        ],
    ),
    (
        "logsumexp grad big seed negzero",
        &[
            0x80000000, 0x80000000, 0x80000000, 0x80000000, 0x80000000, 0x80000000, 0x80000000,
            0x80000000,
        ],
    ),
    (
        "logsumexp grad keep big seed negzero",
        &[
            0x80000000, 0x80000000, 0x80000000, 0x80000000, 0x80000000, 0x80000000, 0x80000000,
            0x80000000,
        ],
    ),
    (
        "logsumexp grad big seed cancel",
        &[
            0x4cbebc20, 0x4cbebc20, 0x00000000, 0x00000000, 0x3e0b40af, 0x3cf8925e, 0x3f1c0594,
            0x3e6596be,
        ],
    ),
    (
        "logsumexp grad keep big seed cancel",
        &[
            0xccbebc20, 0xccbebc20, 0x80000000, 0x80000000, 0x00000000, 0x00000000, 0x00000000,
            0x00000000,
        ],
    ),
    (
        "logsumexp grad inf seed signed",
        &[
            0x00000000, 0xffc00000, 0x00000000, 0x00000000, 0xbe8b40af, 0xbd78925e, 0xbf9c0594,
            0xbee596be,
        ],
    ),
    (
        "logsumexp grad keep inf seed signed",
        &[
            0x00000000, 0xffc00000, 0x00000000, 0x00000000, 0x3f0b40af, 0x3df8925e, 0x401c0594,
            0x3f6596be,
        ],
    ),
    (
        "logsumexp grad inf seed inf",
        &[
            0xffc00000, 0xffc00000, 0xffc00000, 0xffc00000, 0x3e0b40af, 0x3cf8925e, 0x3f1c0594,
            0x3e6596be,
        ],
    ),
    (
        "logsumexp grad keep inf seed inf",
        &[
            0x00000000, 0xffc00000, 0x00000000, 0x00000000, 0x3e0b40af, 0x3cf8925e, 0x3f1c0594,
            0x3e6596be,
        ],
    ),
    (
        "logsumexp grad inf seed nan",
        &[
            0x00000000, 0xffc00000, 0x00000000, 0x00000000, 0x7fc00000, 0x7fc00000, 0x7fc00000,
            0x7fc00000,
        ],
    ),
    (
        "logsumexp grad keep inf seed nan",
        &[
            0x00000000, 0xffc00000, 0x00000000, 0x00000000, 0x3e0b40af, 0x3cf8925e, 0x3f1c0594,
            0x3e6596be,
        ],
    ),
    (
        "logsumexp grad inf seed negzero",
        &[
            0x80000000, 0xffc00000, 0x80000000, 0x80000000, 0x80000000, 0x80000000, 0x80000000,
            0x80000000,
        ],
    ),
    (
        "logsumexp grad keep inf seed negzero",
        &[
            0x80000000, 0xffc00000, 0x80000000, 0x80000000, 0x80000000, 0x80000000, 0x80000000,
            0x80000000,
        ],
    ),
    (
        "logsumexp grad inf seed cancel",
        &[
            0x00000000, 0xffc00000, 0x00000000, 0x00000000, 0x3e0b40af, 0x3cf8925e, 0x3f1c0594,
            0x3e6596be,
        ],
    ),
    (
        "logsumexp grad keep inf seed cancel",
        &[
            0x80000000, 0xffc00000, 0x80000000, 0x80000000, 0x00000000, 0x00000000, 0x00000000,
            0x00000000,
        ],
    ),
    (
        "logsumexp grad ninf seed signed",
        &[
            0x3e0a4977, 0x00000000, 0x3ebbf394, 0x3f7f73da, 0xbe8b40af, 0xbd78925e, 0xbf9c0594,
            0xbee596be,
        ],
    ),
    (
        "logsumexp grad keep ninf seed signed",
        &[
            0x3d3861f4, 0x00000000, 0x3dfa9a1b, 0x3eaa4d3c, 0x3f0b40af, 0x3df8925e, 0x401c0594,
            0x3f6596be,
        ],
    ),
    (
        "logsumexp grad ninf seed inf",
        &[
            0x7f800000, 0xffc00000, 0x7f800000, 0x7f800000, 0x3e0b40af, 0x3cf8925e, 0x3f1c0594,
            0x3e6596be,
        ],
    ),
    (
        "logsumexp grad keep ninf seed inf",
        &[
            0x3db861f4, 0x00000000, 0x3e7a9a1b, 0x3f2a4d3c, 0x3e0b40af, 0x3cf8925e, 0x3f1c0594,
            0x3e6596be,
        ],
    ),
    (
        "logsumexp grad ninf seed nan",
        &[
            0x3db861f4, 0x00000000, 0x3e7a9a1b, 0x3f2a4d3c, 0x7fc00000, 0x7fc00000, 0x7fc00000,
            0x7fc00000,
        ],
    ),
    (
        "logsumexp grad keep ninf seed nan",
        &[
            0x3db861f4, 0x00000000, 0x3e7a9a1b, 0x3f2a4d3c, 0x3e0b40af, 0x3cf8925e, 0x3f1c0594,
            0x3e6596be,
        ],
    ),
    (
        "logsumexp grad ninf seed negzero",
        &[
            0x80000000, 0x80000000, 0x80000000, 0x80000000, 0x80000000, 0x80000000, 0x80000000,
            0x80000000,
        ],
    ),
    (
        "logsumexp grad keep ninf seed negzero",
        &[
            0x80000000, 0x80000000, 0x80000000, 0x80000000, 0x80000000, 0x80000000, 0x80000000,
            0x80000000,
        ],
    ),
    (
        "logsumexp grad ninf seed cancel",
        &[
            0x4b096032, 0x00000000, 0x4bbab689, 0x4c7dc4f1, 0x3e0b40af, 0x3cf8925e, 0x3f1c0594,
            0x3e6596be,
        ],
    ),
    (
        "logsumexp grad keep ninf seed cancel",
        &[
            0xcb096032, 0x80000000, 0xcbbab689, 0xcc7dc4f1, 0x00000000, 0x00000000, 0x00000000,
            0x00000000,
        ],
    ),
    (
        "logsumexp grad allinf seed signed",
        &[
            0xffc00000, 0xffc00000, 0xffc00000, 0xffc00000, 0xbe8b40af, 0xbd78925e, 0xbf9c0594,
            0xbee596be,
        ],
    ),
    (
        "logsumexp grad keep allinf seed signed",
        &[
            0xffc00000, 0xffc00000, 0xffc00000, 0xffc00000, 0x3f0b40af, 0x3df8925e, 0x401c0594,
            0x3f6596be,
        ],
    ),
    (
        "logsumexp grad allinf seed inf",
        &[
            0xffc00000, 0xffc00000, 0xffc00000, 0xffc00000, 0x3e0b40af, 0x3cf8925e, 0x3f1c0594,
            0x3e6596be,
        ],
    ),
    (
        "logsumexp grad keep allinf seed inf",
        &[
            0xffc00000, 0xffc00000, 0xffc00000, 0xffc00000, 0x3e0b40af, 0x3cf8925e, 0x3f1c0594,
            0x3e6596be,
        ],
    ),
    (
        "logsumexp grad allinf seed nan",
        &[
            0xffc00000, 0xffc00000, 0xffc00000, 0xffc00000, 0x7fc00000, 0x7fc00000, 0x7fc00000,
            0x7fc00000,
        ],
    ),
    (
        "logsumexp grad keep allinf seed nan",
        &[
            0xffc00000, 0xffc00000, 0xffc00000, 0xffc00000, 0x3e0b40af, 0x3cf8925e, 0x3f1c0594,
            0x3e6596be,
        ],
    ),
    (
        "logsumexp grad allinf seed negzero",
        &[
            0xffc00000, 0xffc00000, 0xffc00000, 0xffc00000, 0x80000000, 0x80000000, 0x80000000,
            0x80000000,
        ],
    ),
    (
        "logsumexp grad keep allinf seed negzero",
        &[
            0xffc00000, 0xffc00000, 0xffc00000, 0xffc00000, 0x80000000, 0x80000000, 0x80000000,
            0x80000000,
        ],
    ),
    (
        "logsumexp grad allinf seed cancel",
        &[
            0xffc00000, 0xffc00000, 0xffc00000, 0xffc00000, 0x3e0b40af, 0x3cf8925e, 0x3f1c0594,
            0x3e6596be,
        ],
    ),
    (
        "logsumexp grad keep allinf seed cancel",
        &[
            0xffc00000, 0xffc00000, 0xffc00000, 0xffc00000, 0x00000000, 0x00000000, 0x00000000,
            0x00000000,
        ],
    ),
    (
        "logsumexp grad allninf seed signed",
        &[
            0xffc00000, 0xffc00000, 0xffc00000, 0xffc00000, 0xbe8b40af, 0xbd78925e, 0xbf9c0594,
            0xbee596be,
        ],
    ),
    (
        "logsumexp grad keep allninf seed signed",
        &[
            0xffc00000, 0xffc00000, 0xffc00000, 0xffc00000, 0x3f0b40af, 0x3df8925e, 0x401c0594,
            0x3f6596be,
        ],
    ),
    (
        "logsumexp grad allninf seed inf",
        &[
            0xffc00000, 0xffc00000, 0xffc00000, 0xffc00000, 0x3e0b40af, 0x3cf8925e, 0x3f1c0594,
            0x3e6596be,
        ],
    ),
    (
        "logsumexp grad keep allninf seed inf",
        &[
            0xffc00000, 0xffc00000, 0xffc00000, 0xffc00000, 0x3e0b40af, 0x3cf8925e, 0x3f1c0594,
            0x3e6596be,
        ],
    ),
    (
        "logsumexp grad allninf seed nan",
        &[
            0xffc00000, 0xffc00000, 0xffc00000, 0xffc00000, 0x7fc00000, 0x7fc00000, 0x7fc00000,
            0x7fc00000,
        ],
    ),
    (
        "logsumexp grad keep allninf seed nan",
        &[
            0xffc00000, 0xffc00000, 0xffc00000, 0xffc00000, 0x3e0b40af, 0x3cf8925e, 0x3f1c0594,
            0x3e6596be,
        ],
    ),
    (
        "logsumexp grad allninf seed negzero",
        &[
            0xffc00000, 0xffc00000, 0xffc00000, 0xffc00000, 0x80000000, 0x80000000, 0x80000000,
            0x80000000,
        ],
    ),
    (
        "logsumexp grad keep allninf seed negzero",
        &[
            0xffc00000, 0xffc00000, 0xffc00000, 0xffc00000, 0x80000000, 0x80000000, 0x80000000,
            0x80000000,
        ],
    ),
    (
        "logsumexp grad allninf seed cancel",
        &[
            0xffc00000, 0xffc00000, 0xffc00000, 0xffc00000, 0x3e0b40af, 0x3cf8925e, 0x3f1c0594,
            0x3e6596be,
        ],
    ),
    (
        "logsumexp grad keep allninf seed cancel",
        &[
            0xffc00000, 0xffc00000, 0xffc00000, 0xffc00000, 0x00000000, 0x00000000, 0x00000000,
            0x00000000,
        ],
    ),
    (
        "logsumexp grad nan seed signed",
        &[
            0x7fc00000, 0x7fc00000, 0x7fc00000, 0x7fc00000, 0xbe8b40af, 0xbd78925e, 0xbf9c0594,
            0xbee596be,
        ],
    ),
    (
        "logsumexp grad keep nan seed signed",
        &[
            0x7fc00000, 0x7fc00000, 0x7fc00000, 0x7fc00000, 0x3f0b40af, 0x3df8925e, 0x401c0594,
            0x3f6596be,
        ],
    ),
    (
        "logsumexp grad nan seed inf",
        &[
            0x7fc00000, 0x7fc00000, 0x7fc00000, 0x7fc00000, 0x3e0b40af, 0x3cf8925e, 0x3f1c0594,
            0x3e6596be,
        ],
    ),
    (
        "logsumexp grad keep nan seed inf",
        &[
            0x7fc00000, 0x7fc00000, 0x7fc00000, 0x7fc00000, 0x3e0b40af, 0x3cf8925e, 0x3f1c0594,
            0x3e6596be,
        ],
    ),
    (
        "logsumexp grad nan seed nan",
        &[
            0x7fc00000, 0x7fc00000, 0x7fc00000, 0x7fc00000, 0x7fc00000, 0x7fc00000, 0x7fc00000,
            0x7fc00000,
        ],
    ),
    (
        "logsumexp grad keep nan seed nan",
        &[
            0x7fc00000, 0x7fc00000, 0x7fc00000, 0x7fc00000, 0x3e0b40af, 0x3cf8925e, 0x3f1c0594,
            0x3e6596be,
        ],
    ),
    (
        "logsumexp grad nan seed negzero",
        &[
            0x7fc00000, 0x7fc00000, 0x7fc00000, 0x7fc00000, 0x80000000, 0x80000000, 0x80000000,
            0x80000000,
        ],
    ),
    (
        "logsumexp grad keep nan seed negzero",
        &[
            0x7fc00000, 0x7fc00000, 0x7fc00000, 0x7fc00000, 0x80000000, 0x80000000, 0x80000000,
            0x80000000,
        ],
    ),
    (
        "logsumexp grad nan seed cancel",
        &[
            0x7fc00000, 0x7fc00000, 0x7fc00000, 0x7fc00000, 0x3e0b40af, 0x3cf8925e, 0x3f1c0594,
            0x3e6596be,
        ],
    ),
    (
        "logsumexp grad keep nan seed cancel",
        &[
            0x7fc00000, 0x7fc00000, 0x7fc00000, 0x7fc00000, 0x00000000, 0x00000000, 0x00000000,
            0x00000000,
        ],
    ),
    (
        "logsumexp grad hi seed signed",
        &[
            0x3d44f7a6, 0x3e05da6c, 0x3eb5ece5, 0x3f774320, 0xbe8b40af, 0xbd78925e, 0xbf9c0594,
            0xbee596be,
        ],
    ),
    (
        "logsumexp grad keep hi seed signed",
        &[
            0x3c834fc4, 0x3d327890, 0x3df29131, 0x3ea4d76b, 0x3f0b40af, 0x3df8925e, 0x401c0594,
            0x3f6596be,
        ],
    ),
    (
        "logsumexp grad hi seed inf",
        &[
            0x7f800000, 0x7f800000, 0x7f800000, 0x7f800000, 0x3e0b40af, 0x3cf8925e, 0x3f1c0594,
            0x3e6596be,
        ],
    ),
    (
        "logsumexp grad keep hi seed inf",
        &[
            0x3d034fc4, 0x3db27890, 0x3e729131, 0x3f24d76b, 0x3e0b40af, 0x3cf8925e, 0x3f1c0594,
            0x3e6596be,
        ],
    ),
    (
        "logsumexp grad hi seed nan",
        &[
            0x3d034fc4, 0x3db27890, 0x3e729131, 0x3f24d76b, 0x7fc00000, 0x7fc00000, 0x7fc00000,
            0x7fc00000,
        ],
    ),
    (
        "logsumexp grad keep hi seed nan",
        &[
            0x3d034fc4, 0x3db27890, 0x3e729131, 0x3f24d76b, 0x3e0b40af, 0x3cf8925e, 0x3f1c0594,
            0x3e6596be,
        ],
    ),
    (
        "logsumexp grad hi seed negzero",
        &[
            0x80000000, 0x80000000, 0x80000000, 0x80000000, 0x80000000, 0x80000000, 0x80000000,
            0x80000000,
        ],
    ),
    (
        "logsumexp grad keep hi seed negzero",
        &[
            0x80000000, 0x80000000, 0x80000000, 0x80000000, 0x80000000, 0x80000000, 0x80000000,
            0x80000000,
        ],
    ),
    (
        "logsumexp grad hi seed cancel",
        &[
            0x4a43ab65, 0x4b04f8a2, 0x4bb4ba03, 0x4c75a208, 0x3e0b40af, 0x3cf8925e, 0x3f1c0594,
            0x3e6596be,
        ],
    ),
    (
        "logsumexp grad keep hi seed cancel",
        &[
            0xca43ab65, 0xcb04f8a2, 0xcbb4ba03, 0xcc75a208, 0x00000000, 0x00000000, 0x00000000,
            0x00000000,
        ],
    ),
    (
        "logsumexp grad zeros seed signed",
        &[
            0x3ec00000, 0x3ec00000, 0x3ec00000, 0x3ec00000, 0xbe8b40af, 0xbd78925e, 0xbf9c0594,
            0xbee596be,
        ],
    ),
    (
        "logsumexp grad keep zeros seed signed",
        &[
            0x3e000000, 0x3e000000, 0x3e000000, 0x3e000000, 0x3f0b40af, 0x3df8925e, 0x401c0594,
            0x3f6596be,
        ],
    ),
    (
        "logsumexp grad zeros seed inf",
        &[
            0x7f800000, 0x7f800000, 0x7f800000, 0x7f800000, 0x3e0b40af, 0x3cf8925e, 0x3f1c0594,
            0x3e6596be,
        ],
    ),
    (
        "logsumexp grad keep zeros seed inf",
        &[
            0x3e800000, 0x3e800000, 0x3e800000, 0x3e800000, 0x3e0b40af, 0x3cf8925e, 0x3f1c0594,
            0x3e6596be,
        ],
    ),
    (
        "logsumexp grad zeros seed nan",
        &[
            0x3e800000, 0x3e800000, 0x3e800000, 0x3e800000, 0x7fc00000, 0x7fc00000, 0x7fc00000,
            0x7fc00000,
        ],
    ),
    (
        "logsumexp grad keep zeros seed nan",
        &[
            0x3e800000, 0x3e800000, 0x3e800000, 0x3e800000, 0x3e0b40af, 0x3cf8925e, 0x3f1c0594,
            0x3e6596be,
        ],
    ),
    (
        "logsumexp grad zeros seed negzero",
        &[
            0x80000000, 0x80000000, 0x80000000, 0x80000000, 0x80000000, 0x80000000, 0x80000000,
            0x80000000,
        ],
    ),
    (
        "logsumexp grad keep zeros seed negzero",
        &[
            0x80000000, 0x80000000, 0x80000000, 0x80000000, 0x80000000, 0x80000000, 0x80000000,
            0x80000000,
        ],
    ),
    (
        "logsumexp grad zeros seed cancel",
        &[
            0x4bbebc20, 0x4bbebc20, 0x4bbebc20, 0x4bbebc20, 0x3e0b40af, 0x3cf8925e, 0x3f1c0594,
            0x3e6596be,
        ],
    ),
    (
        "logsumexp grad keep zeros seed cancel",
        &[
            0xcbbebc20, 0xcbbebc20, 0xcbbebc20, 0xcbbebc20, 0x00000000, 0x00000000, 0x00000000,
            0x00000000,
        ],
    ),
    (
        "logsumexp grad deep seed signed",
        &[
            0x3ec00024, 0x3ec00024, 0x3ec00024, 0x3ec00024, 0xbe8b40af, 0xbd78925e, 0xbf9c0594,
            0xbee596be,
        ],
    ),
    (
        "logsumexp grad keep deep seed signed",
        &[
            0x3e000018, 0x3e000018, 0x3e000018, 0x3e000018, 0x3f0b40af, 0x3df8925e, 0x401c0594,
            0x3f6596be,
        ],
    ),
    (
        "logsumexp grad deep seed inf",
        &[
            0x7f800000, 0x7f800000, 0x7f800000, 0x7f800000, 0x3e0b40af, 0x3cf8925e, 0x3f1c0594,
            0x3e6596be,
        ],
    ),
    (
        "logsumexp grad keep deep seed inf",
        &[
            0x3e800018, 0x3e800018, 0x3e800018, 0x3e800018, 0x3e0b40af, 0x3cf8925e, 0x3f1c0594,
            0x3e6596be,
        ],
    ),
    (
        "logsumexp grad deep seed nan",
        &[
            0x3e800018, 0x3e800018, 0x3e800018, 0x3e800018, 0x7fc00000, 0x7fc00000, 0x7fc00000,
            0x7fc00000,
        ],
    ),
    (
        "logsumexp grad keep deep seed nan",
        &[
            0x3e800018, 0x3e800018, 0x3e800018, 0x3e800018, 0x3e0b40af, 0x3cf8925e, 0x3f1c0594,
            0x3e6596be,
        ],
    ),
    (
        "logsumexp grad deep seed negzero",
        &[
            0x80000000, 0x80000000, 0x80000000, 0x80000000, 0x80000000, 0x80000000, 0x80000000,
            0x80000000,
        ],
    ),
    (
        "logsumexp grad keep deep seed negzero",
        &[
            0x80000000, 0x80000000, 0x80000000, 0x80000000, 0x80000000, 0x80000000, 0x80000000,
            0x80000000,
        ],
    ),
    (
        "logsumexp grad deep seed cancel",
        &[
            0x4bbebc44, 0x4bbebc44, 0x4bbebc44, 0x4bbebc44, 0x3e0b40af, 0x3cf8925e, 0x3f1c0594,
            0x3e6596be,
        ],
    ),
    (
        "logsumexp grad keep deep seed cancel",
        &[
            0xcbbebc44, 0xcbbebc44, 0xcbbebc44, 0xcbbebc44, 0x00000000, 0x00000000, 0x00000000,
            0x00000000,
        ],
    ),
    (
        "logsumexp grad ninfone seed signed",
        &[
            0x00000000, 0x00000000, 0x00000000, 0x3fc00000, 0xbe8b40af, 0xbd78925e, 0xbf9c0594,
            0xbee596be,
        ],
    ),
    (
        "logsumexp grad keep ninfone seed signed",
        &[
            0x00000000, 0x00000000, 0x00000000, 0x3f000000, 0x3f0b40af, 0x3df8925e, 0x401c0594,
            0x3f6596be,
        ],
    ),
    (
        "logsumexp grad ninfone seed inf",
        &[
            0xffc00000, 0xffc00000, 0xffc00000, 0x7f800000, 0x3e0b40af, 0x3cf8925e, 0x3f1c0594,
            0x3e6596be,
        ],
    ),
    (
        "logsumexp grad keep ninfone seed inf",
        &[
            0x00000000, 0x00000000, 0x00000000, 0x3f800000, 0x3e0b40af, 0x3cf8925e, 0x3f1c0594,
            0x3e6596be,
        ],
    ),
    (
        "logsumexp grad ninfone seed nan",
        &[
            0x00000000, 0x00000000, 0x00000000, 0x3f800000, 0x7fc00000, 0x7fc00000, 0x7fc00000,
            0x7fc00000,
        ],
    ),
    (
        "logsumexp grad keep ninfone seed nan",
        &[
            0x00000000, 0x00000000, 0x00000000, 0x3f800000, 0x3e0b40af, 0x3cf8925e, 0x3f1c0594,
            0x3e6596be,
        ],
    ),
    (
        "logsumexp grad ninfone seed negzero",
        &[
            0x80000000, 0x80000000, 0x80000000, 0x80000000, 0x80000000, 0x80000000, 0x80000000,
            0x80000000,
        ],
    ),
    (
        "logsumexp grad keep ninfone seed negzero",
        &[
            0x80000000, 0x80000000, 0x80000000, 0x80000000, 0x80000000, 0x80000000, 0x80000000,
            0x80000000,
        ],
    ),
    (
        "logsumexp grad ninfone seed cancel",
        &[
            0x00000000, 0x00000000, 0x00000000, 0x4cbebc20, 0x3e0b40af, 0x3cf8925e, 0x3f1c0594,
            0x3e6596be,
        ],
    ),
    (
        "logsumexp grad keep ninfone seed cancel",
        &[
            0x80000000, 0x80000000, 0x80000000, 0xccbebc20, 0x00000000, 0x00000000, 0x00000000,
            0x00000000,
        ],
    ),
    (
        "softmax grad matrix dim0",
        &[
            0xbde74df4, 0xbd390b29, 0xbde74df4, 0x3de74dea, 0x3d390b28, 0x3de74dea,
        ],
    ),
    (
        "log_softmax grad matrix dim0",
        &[
            0x3f9e9cb8, 0xbfedc9d9, 0x3eab0349, 0xbf9e9cb8, 0x3fedc9d9, 0xbeab034a,
        ],
    ),
    (
        "norm grad matrix dim0 keep p1.000000",
        &[
            0x3fc00000, 0x40000000, 0x00000000, 0x3fc00000, 0x40000000, 0x3f000000,
        ],
    ),
    (
        "norm grad matrix dim0 keep p2.000000",
        &[
            0x3eba4472, 0x3f3e26eb, 0x00000000, 0x3fba4472, 0x3fedb0a6, 0x3f000000,
        ],
    ),
    (
        "norm grad matrix dim0 keep p3.000000",
        &[
            0x3dbe0694, 0x3e9d33c9, 0x00000000, 0x3fbe0694, 0x3ff5a0ea, 0x3efffffd,
        ],
    ),
    (
        "norm grad matrix dim0 keep p0.500000",
        &[
            0x40900000, 0x40a53160, 0x00000000, 0x40100000, 0x4050f44d, 0x3f000000,
        ],
    ),
    (
        "norm grad matrix dim0 keep pinf",
        &[
            0x00000000, 0x00000000, 0x00000000, 0x3fc00000, 0x40000000, 0x3f000000,
        ],
    ),
    (
        "softmax grad matrix dim1",
        &[
            0x3e0c4bbe, 0xbef7df1f, 0x3eb1b941, 0x3e2e237d, 0xbf42e9b9, 0x3f1760da,
        ],
    ),
    (
        "log_softmax grad matrix dim1",
        &[
            0x3fc00000, 0xc0000000, 0x3f000000, 0x405d6da2, 0xc01df9ca, 0xbf7dcf68,
        ],
    ),
    (
        "norm grad matrix dim1 keep p1.000000",
        &[
            0x3fc00000, 0xbfc00000, 0x00000000, 0xc0000000, 0x40000000, 0xc0000000,
        ],
    ),
    (
        "norm grad matrix dim1 keep p2.000000",
        &[
            0x3f2bbae2, 0xbfabbae2, 0x00000000, 0xbf69642a, 0x3f91de9a, 0xbfaf0b1f,
        ],
    ),
    (
        "norm grad matrix dim1 keep p3.000000",
        &[
            0x3eb1801f, 0xbfb1801f, 0x00000000, 0xbf15a744, 0x3f69d55a, 0xbfa85c2c,
        ],
    ),
    (
        "norm grad matrix dim1 keep p0.500000",
        &[
            0x4067c3b7, 0xc023e1db, 0x00000000, 0xc0d5f016, 0x40bf5a11, 0xc0aeadf4,
        ],
    ),
    (
        "norm grad matrix dim1 keep pinf",
        &[
            0x00000000, 0xbfc00000, 0x00000000, 0x80000000, 0x00000000, 0xc0000000,
        ],
    ),
];
