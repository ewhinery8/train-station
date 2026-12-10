//! Decimal-row agreement of the oracle and the cancelled-form fault controls for the real gates.

use super::{FORWARD_MAX_ULP, KINDS, Kind, oracle_forward, oracle_gradient};
use crate::correctness::oracle::score::ELEMENTWISE_VJP_MAX_ULP;
use crate::correctness::oracle::{
    OracleStatus, SignedZeroRule, libm_erf, score_forward, score_vjp, ulp_distance,
};

/// Decimal-generated rows from
/// the maintainers' `ts28-gelu/make_fixtures.py` evidence script (not in the repository):
/// `(x, tanh_forward, erf_forward, tanh_gradient_seed_1, erf_gradient_seed_1)` as f32 bits.
const ROWS: &[[u32; 5]] = &[
    [0xff7fffff, 0x80000000, 0x80000000, 0x80000000, 0x80000000],
    [0xe0ad78eb, 0x80000000, 0x80000000, 0x80000000, 0x80000000],
    [0xc2c80001, 0x80000000, 0x80000000, 0x80000000, 0x80000000],
    [0xc2480000, 0x80000000, 0x80000000, 0x80000000, 0x80000000],
    [0xc1680001, 0x80000000, 0x80000000, 0x80000000, 0x80000001],
    [0xc1680000, 0x80000000, 0x80000000, 0x80000000, 0x80000001],
    [0xc167ffff, 0x80000000, 0x80000000, 0x80000000, 0x80000001],
    [0xc165b275, 0x80000000, 0x80000000, 0x80000000, 0x80000007],
    [0xc165b274, 0x80000000, 0x80000001, 0x80000000, 0x80000007],
    [0xc1640001, 0x80000000, 0x80000002, 0x80000000, 0x80000020],
    [0xc1640000, 0x80000000, 0x80000002, 0x80000000, 0x80000020],
    [0xc163ffff, 0x80000000, 0x80000002, 0x80000000, 0x80000020],
    [0xc1600001, 0x80000000, 0x8000004e, 0x80000000, 0x80000442],
    [0xc1600000, 0x80000000, 0x8000004e, 0x80000000, 0x80000442],
    [0xc15fffff, 0x80000000, 0x8000004e, 0x80000000, 0x80000442],
    [0xc1580001, 0x80000000, 0x8001263d, 0x80000000, 0x800f83f9],
    [0xc1580000, 0x80000000, 0x8001263e, 0x80000000, 0x800f8406],
    [0xc157ffff, 0x80000000, 0x8001263f, 0x80000000, 0x800f8413],
    [0xc1540001, 0x80000000, 0x80208ca1, 0x80000000, 0x8157a02f],
    [0xc1540000, 0x80000000, 0x80208cbc, 0x80000000, 0x8157a0e1],
    [0xc153ffff, 0x80000000, 0x80208cd7, 0x80000000, 0x8157a192],
    [0xc1500001, 0x80000000, 0x81d87ada, 0x80000000, 0x83afe0c2],
    [0xc1500000, 0x80000000, 0x81d87b8a, 0x80000000, 0x83afe150],
    [0xc14fffff, 0x80000000, 0x81d87c3a, 0x80000000, 0x83afe1de],
    [0xc1400001, 0x80000000, 0x8add5fbf, 0x80000000, 0x8ca603d9],
    [0xc1400000, 0x80000000, 0x8add6065, 0x80000000, 0x8ca60455],
    [0xc13fffff, 0x80000000, 0x8add610b, 0x80000000, 0x8ca604d1],
    [0xc1300001, 0x80000000, 0x9326839c, 0x80000000, 0x94e4ed47],
    [0xc1300000, 0x80000000, 0x9326840f, 0x80000000, 0x94e4ede3],
    [0xc12fffff, 0x80000000, 0x93268481, 0x80000000, 0x94e4ee7f],
    [0xc12c557a, 0x80000000, 0x94fc04f2, 0x8000000d, 0x96a9a147],
    [0xc12c5579, 0x80000001, 0x94fc059c, 0x8000000d, 0x96a9a1b8],
    [0xc12003e8, 0x822059f8, 0x9ab67d03, 0x846590f2, 0x9c6416b3],
    [0xc1200064, 0x822388f5, 0x9ab80fa8, 0x846a1615, 0x9c6608e7],
    [0xc1200001, 0x8223e394, 0x9ab83c28, 0x846a96bd, 0x9c663ff6],
    [0xc1200000, 0x8223e47f, 0x9ab83c9b, 0x846a980a, 0x9c664084],
    [0xc11fffff, 0x8223e569, 0x9ab83d0e, 0x846a9957, 0x9c664112],
    [0xc11fff9c, 0x8224403b, 0x9ab86999, 0x846b1a47, 0x9c66782f],
    [0xc11ffc18, 0x822782e0, 0x9aba0072, 0x846fbb14, 0x9c686f87],
    [0xc1180001, 0x8a0ab692, 0x9e3c5282, 0x8c34698d, 0x9fdf94a5],
    [0xc1180000, 0x8a0ab747, 0x9e3c52f1, 0x8c346a76, 0x9fdf9528],
    [0xc117ffff, 0x8a0ab7fb, 0x9e3c5361, 0x8c346b5e, 0x9fdf95ac],
    [0xc11003e8, 0x912666e2, 0xa1949d4e, 0x9343cf14, 0xa3272933],
    [0xc1100064, 0x91291cce, 0xa195c444, 0x9346f6a7, 0xa32870da],
    [0xc1100001, 0x912969d1, 0xa195e4d9, 0x93475044, 0xa328950c],
    [0xc1100000, 0x91296a98, 0xa195e52e, 0x9347512c, 0xa3289569],
    [0xc10fffff, 0x91296b5f, 0xa195e582, 0x93475214, 0xa32895c7],
    [0xc10fff9c, 0x9129b885, 0xa196061e, 0x9347abda, 0xa328ba00],
    [0xc10ffc18, 0x912c7c21, 0xa1972fd8, 0x934ae32d, 0xa32a04af],
    [0xc1080001, 0x979d707d, 0xa4b9cb51, 0x99a6bb29, 0xa64555e3],
    [0xc1080000, 0x979d7123, 0xa4b9cbb4, 0x99a6bbd8, 0xa645564a],
    [0xc107ffff, 0x979d71ca, 0xa4b9cc16, 0x99a6bc86, 0xa64556b2],
    [0xc10601e8, 0x991dd6bf, 0xa584c9c3, 0x9b22b2e9, 0xa70af7ab],
    [0xc105fe64, 0x992016c0, 0xa585bee9, 0x9b24fcbc, 0xa70bf48b],
    [0xc105fe01, 0x9920569a, 0xa585d9fb, 0x9b253dab, 0xa70c1078],
    [0xc105fe00, 0x9920573f, 0xa585da41, 0x9b253e53, 0xa70c10c0],
    [0xc105fdff, 0x992057e4, 0xa585da87, 0x9b253efb, 0xa70c1109],
    [0xc105fd9c, 0x992097d8, 0xa585f59f, 0x9b258004, 0xa70c2cfb],
    [0xc105fa18, 0x9922e1c3, 0xa586ece6, 0x9b27d3c9, 0xa70d2c06],
    [0xc10003e8, 0x9d6771b6, 0xa7b1f1d9, 0x9f5b7f98, 0xa931e29b],
    [0xc1000064, 0x9d6a7a5b, 0xa7b32b98, 0x9f5e5512, 0xa9331752],
    [0xc1000001, 0x9d6ad065, 0xa7b34e3d, 0x9f5ea56f, 0xa9333967],
    [0xc1000000, 0x9d6ad144, 0xa7b34e96, 0x9f5ea63f, 0xa93339bf],
    [0xc0ffffff, 0x9d6ad1b3, 0xa7b34ec3, 0x9f5ea6a7, 0xa93339ec],
    [0xc0ffff9c, 0x9d6afcc4, 0xa7b36018, 0x9f5ecee1, 0xa9334af9],
    [0xc0fffc18, 0x9d6c85ae, 0xa7b3fdf1, 0x9f603dd7, 0xa933e646],
    [0xc0f00001, 0xa2942c56, 0xaa86b913, 0xa47a1bb6, 0xabfc755d],
    [0xc0f00000, 0xa2942c95, 0xaa86b932, 0xa47a1c1d, 0xabfc7597],
    [0xc0efffff, 0xa2942cd3, 0xaa86b952, 0xa47a1c85, 0xabfc75d1],
    [0xc0e66ae8, 0xa564eea0, 0xac17eeb3, 0xa733a667, 0xad88a811],
    [0xc0e66764, 0xa5662b40, 0xac1866fd, 0xa73499f8, 0xad89122a],
    [0xc0e66701, 0xa5664e2f, 0xac18743e, 0xa734b4d6, 0xad891ddb],
    [0xc0e66700, 0xa5664e89, 0xac187460, 0xa734b51c, 0xad891df9],
    [0xc0e666ff, 0xa5664ee3, 0xac187483, 0xa734b561, 0xad891e17],
    [0xc0e6669c, 0xa56671d7, 0xac1881c5, 0xa734d044, 0xad8929c9],
    [0xc0e66318, 0xa567b084, 0xac18fa81, 0xa735c560, 0xad899445],
    [0xc0e003e8, 0xa725e5d3, 0xad1d13ff, 0xa8f7acd7, 0xae895933],
    [0xc0e00064, 0xa726c00e, 0xad1d8ce3, 0xa8f8ebbc, 0xae89c0bd],
    [0xc0e00001, 0xa726d821, 0xad1d9a35, 0xa8f90ee9, 0xae89cc26],
    [0xc0e00000, 0xa726d85f, 0xad1d9a58, 0xa8f90f44, 0xae89cc43],
    [0xc0dfffff, 0xa726d89d, 0xad1d9a7a, 0xa8f90f9f, 0xae89cc61],
    [0xc0dfff9c, 0xa726f0b3, 0xad1da7cd, 0xa8f932d0, 0xae89d7ca],
    [0xc0dffc18, 0xa727cc46, 0xad1e2122, 0xa8fa73a0, 0xae8a3fb2],
    [0xc0dd1ae8, 0xa7f2bc2a, 0xad93c34c, 0xa9b10eba, 0xaeff0a24],
    [0xc0dd1764, 0xa7f3f429, 0xad943389, 0xa9b1ed50, 0xaeffc7ca],
    [0xc0dd1701, 0xa7f41693, 0xad943fe7, 0xa9b205dd, 0xaeffdcaf],
    [0xc0dd1700, 0xa7f416ec, 0xad944007, 0xa9b2061d, 0xaeffdce5],
    [0xc0dd16ff, 0xa7f41745, 0xad944027, 0xa9b2065c, 0xaeffdd1b],
    [0xc0dd169c, 0xa7f439b4, 0xad944c86, 0xa9b21eec, 0xaefff201],
    [0xc0dd1318, 0xa7f57393, 0xad94bd2a, 0xa9b2fed1, 0xaf005828],
    [0xc0d00001, 0xab30b765, 0xaf8f8201, 0xace7a25f, 0xb0e8f727],
    [0xc0d00000, 0xab30b79f, 0xaf8f821f, 0xace7a2a9, 0xb0e8f755],
    [0xc0cfffff, 0xab30b7d9, 0xaf8f823c, 0xace7a2f3, 0xb0e8f783],
    [0xc0c63de8, 0xad6dbb15, 0xb0f80ac1, 0xaf0f6125, 0xb23fd8e0],
    [0xc0c63a64, 0xad6eb7a0, 0xb0f8b396, 0xaf0ff512, 0xb2405808],
    [0xc0c63a01, 0xad6ed377, 0xb0f8c630, 0xaf100560, 0xb240660a],
    [0xc0c63a00, 0xad6ed3bf, 0xb0f8c660, 0xaf10058a, 0xb240662e],
    [0xc0c639ff, 0xad6ed407, 0xb0f8c690, 0xaf1005b4, 0xb2406653],
    [0xc0c6399c, 0xad6eefe2, 0xb0f8d92a, 0xaf101605, 0xb2407455],
    [0xc0c63618, 0xad6fedab, 0xb0f98289, 0xaf10aaa6, 0xb240f3e2],
    [0xc0c003e8, 0xaeb8c876, 0xb1cad024, 0xb053099a, 0xb317ea19],
    [0xc0c00064, 0xaeb9824c, 0xb1cb55d3, 0xb053d73a, 0xb3184b6e],
    [0xc0c00001, 0xaeb996c8, 0xb1cb648d, 0xb053ede4, 0xb3185626],
    [0xc0c00000, 0xaeb996fd, 0xb1cb64b3, 0xb053ee1e, 0xb3185642],
    [0xc0bfffff, 0xaeb99732, 0xb1cb64d9, 0xb053ee59, 0xb318565e],
    [0xc0bfff9c, 0xaeb9abb0, 0xb1cb7394, 0xb0540505, 0xb3186117],
    [0xc0bffc18, 0xaeba6663, 0xb1cbf9ac, 0xb054d392, 0xb318c2b6],
    [0xc0b77fe8, 0xb06ff73b, 0xb2f110d1, 0xb1fdc6f5, 0xb42c83e5],
    [0xc0b77c64, 0xb070d6ab, 0xb2f1a8a0, 0xb1feab09, 0xb42ced33],
    [0xc0b77c01, 0xb070ef4b, 0xb2f1b958, 0xb1fec42c, 0xb42cf8cc],
    [0xc0b77c00, 0xb070ef8b, 0xb2f1b983, 0xb1fec46d, 0xb42cf8ea],
    [0xc0b77bff, 0xb070efca, 0xb2f1b9af, 0xb1fec4ae, 0xb42cf908],
    [0xc0b77b9c, 0xb071086d, 0xb2f1ca68, 0xb1feddd3, 0xb42d04a2],
    [0xc0b77818, 0xb071e8d3, 0xb2f262a8, 0xb1ffc2d8, 0xb42d6e3c],
    [0xc0b4d6e8, 0xb0f05ae1, 0xb341536a, 0xb2780647, 0xb488552f],
    [0xc0b4d364, 0xb0f1353d, 0xb341cb60, 0xb278df7d, 0xb488a71c],
    [0xc0b4d301, 0xb0f14d4e, 0xb341d897, 0xb278f76d, 0xb488b022],
    [0xc0b4d300, 0xb0f14d8d, 0xb341d8b9, 0xb278f7ab, 0xb488b039],
    [0xc0b4d2ff, 0xb0f14dcb, 0xb341d8db, 0xb278f7e9, 0xb488b051],
    [0xc0b4d29c, 0xb0f165de, 0xb341e613, 0xb2790fdb, 0xb488b957],
    [0xc0b4cf18, 0xb0f24125, 0xb3425e62, 0xb279e9f1, 0xb4890b7e],
    [0xc0b00001, 0xb1cbabe1, 0xb3e049c6, 0xb348db0e, 0xb519e806],
    [0xc0b00000, 0xb1cbac13, 0xb3e049ec, 0xb348db3e, 0xb519e81f],
    [0xc0afffff, 0xb1cbac45, 0xb3e04a13, 0xb348db6e, 0xb519e839],
    [0xc08fffff, 0xb6ac5c5c, 0xb7804215, 0xb7f5f942, 0xb88fb763],
    [0xc0400001, 0xbb6e6144, 0xbb84b346, 0xbc3dcb7c, 0xbc43b7a5],
    [0xc0200000, 0xbc7723ff, 0xbc7e590f, 0xbd1b731d, 0xbd1a0e15],
    [0xbfffffff, 0xbd39f7c7, 0xbd3a5e7f, 0xbdb054d0, 0xbdae8e04],
    [0xbfa00001, 0xbe0775ed, 0xbe073b50, 0xbdfadd6c, 0xbdfb3600],
    [0xbf800000, 0xbe229e91, 0xbe227686, 0xbda9e913, 0xbdaaa14d],
    [0xbf666665, 0xbe29c002, 0xbe29a13c, 0xbd618e1f, 0xbd62fc7d],
    [0xbf40a191, 0xbe2e1f2a, 0xbe2e0ce8, 0xb5e0765b, 0xb99855e8],
    [0xbf40a155, 0xbe2e1f2a, 0xbe2e0ce8, 0xb40ef7ee, 0xb997870a],
    [0xbf40a150, 0xbe2e1f2a, 0xbe2e0ce8, 0xb1a7b202, 0xb99775cd],
    [0xbf40a14b, 0xbe2e1f2a, 0xbe2e0ce8, 0x34047cd2, 0xb9976490],
    [0xbf40a10f, 0xbe2e1f2a, 0xbe2e0ce8, 0x35df275d, 0xb99695b2],
    [0xbf407d6a, 0xbe2e1f25, 0xbe2e0cee, 0x397753ee, 0xb85d07ca],
    [0xbf40758a, 0xbe2e1f23, 0xbe2e0cef, 0x3996cf0e, 0xb5653b4b],
    [0xbf40756c, 0xbe2e1f23, 0xbe2e0cef, 0x3997367a, 0xb3b0eb53],
    [0xbf407568, 0xbe2e1f23, 0xbe2e0cef, 0x39974444, 0x32b005cd],
    [0xbf407560, 0xbe2e1f23, 0xbe2e0cef, 0x39975fd8, 0x3472ed89],
    [0xbf4074e8, 0xbe2e1f23, 0xbe2e0cef, 0x3998fd87, 0x365e4d38],
    [0xbf400000, 0xbe2e1ed2, 0xbe2e0cc0, 0x3a8b2a36, 0x3a4af8ef],
    [0xbeffffff, 0xbe1dfd25, 0xbe1df8a2, 0x3e07d030, 0x3e07af5d],
    [0xbdccccce, 0xbd3c7c96, 0xbd3c7c8d, 0x3ed748eb, 0x3ed748c0],
    [0xba83126f, 0xba02f7a9, 0xba02f7a9, 0x3eff976b, 0x3eff976b],
    [0xb3d6bf94, 0xb356bf93, 0xb356bf93, 0x3efffffd, 0x3efffffd],
    [0x8da24261, 0x8d224261, 0x8d224261, 0x3f000000, 0x3f000000],
    [0x80800000, 0x80400000, 0x80400000, 0x3f000000, 0x3f000000],
    [0x800116c1, 0x80008b60, 0x80008b60, 0x3f000000, 0x3f000000],
    [0x00000000, 0x00000000, 0x00000000, 0x3f000000, 0x3f000000],
    [0x000116c2, 0x00008b61, 0x00008b61, 0x3f000000, 0x3f000000],
    [0x0da24261, 0x0d224261, 0x0d224261, 0x3f000000, 0x3f000000],
    [0x3a83126e, 0x3a032d34, 0x3a032d34, 0x3f00344a, 0x3f00344a],
    [0x3dcccccd, 0x3d5d1d05, 0x3d5d1d0d, 0x3f145b8a, 0x3f145ba0],
    [0x3e800001, 0x3e194480, 0x3e1944d3, 0x3f3202ba, 0x3f3203fd],
    [0x3f3fffff, 0x3f14784b, 0x3f147ccf, 0x3f7fba6a, 0x3f7fcd41],
    [0x3f666666, 0x3f3bf666, 0x3f3bfe17, 0x3f870c71, 0x3f8717e4],
    [0x3f800001, 0x3f57585e, 0x3f576261, 0x3f8a9e91, 0x3f8aaa15],
    [0x3fbfffff, 0x3fb32528, 0x3fb32c4a, 0x3f9058d4, 0x3f9050e9],
    [0x40000000, 0x3ffa3042, 0x3ffa2d0c, 0x3f8b054d, 0x3f8ae8e0],
    [0x40200001, 0x401f08dd, 0x401f01a8, 0x3f84db99, 0x3f84d071],
    [0x405fffff, 0x405ff5e6, 0x405ff2a8, 0x3f804f63, 0x3f805c77],
    [0x40900000, 0x408ffff5, 0x408fffe0, 0x3f8000f6, 0x3f80023f],
    [0x40b00001, 0x40b00001, 0x40b00001, 0x3f800000, 0x3f800005],
    [0x40ffffff, 0x40ffffff, 0x40ffffff, 0x3f800000, 0x3f800000],
    [0x41200000, 0x41200000, 0x41200000, 0x3f800000, 0x3f800000],
    [0x41500001, 0x41500001, 0x41500001, 0x3f800000, 0x3f800000],
    [0x4247ffff, 0x4247ffff, 0x4247ffff, 0x3f800000, 0x3f800000],
    [0x42c80000, 0x42c80000, 0x42c80000, 0x3f800000, 0x3f800000],
    [0x447a0001, 0x447a0001, 0x447a0001, 0x3f800000, 0x3f800000],
    [0x501502f8, 0x501502f8, 0x501502f8, 0x3f800000, 0x3f800000],
    [0x60ad78ec, 0x60ad78ec, 0x60ad78ec, 0x3f800000, 0x3f800000],
    [0x7149f2cb, 0x7149f2cb, 0x7149f2cb, 0x3f800000, 0x3f800000],
];

/// The oracle is only evidence if it agrees with an evaluation that shares nothing with it.
#[test]
fn oracle_matches_decimal_rows() {
    let inputs: Vec<f32> = ROWS.iter().map(|row| f32::from_bits(row[0])).collect();
    let unit = vec![1.0f32; inputs.len()];

    for kind in KINDS {
        let forward = oracle_forward(kind, &inputs);
        let gradient = oracle_gradient(kind, &inputs, &unit);

        for (index, row) in ROWS.iter().enumerate() {
            for (value, column, limit, what) in [
                (forward[index], kind.forward, FORWARD_MAX_ULP, "forward"),
                (gradient[index], kind.gradient, FORWARD_MAX_ULP, "gradient"),
            ] {
                let expected = f32::from_bits(row[column]);
                let distance = ulp_distance(value as f32, expected, SignedZeroRule::Ignore);

                assert!(
                    distance.is_some_and(|ulp| ulp <= limit),
                    "{} {what} x={:e} oracle={:08x} decimal={:08x}",
                    kind.name,
                    inputs[index],
                    (value as f32).to_bits(),
                    expected.to_bits()
                );
            }
        }
    }
}

/// The integral form gives `0 < gelu(x)-x/2 < x²` for tiny nonzero x of either sign.
/// This certifies the side of a midpoint even when no F64 sum can retain the correction.
#[test]
#[allow(clippy::print_stdout)] // per-ISA executed evidence in the focused gate
fn erf_subnormal_targets_certify_midpoints_and_reject_wrong_classes() {
    use train_station::Tensor;

    use crate::correctness::oracle::tests::test_support::{Threading, isas};

    let mut inputs = Vec::new();
    for magnitude in (0..=64)
        .chain(0x007f_fff8..=0x0080_0008)
        .chain(0x00ff_fff8..0x0100_0000)
    {
        inputs.extend([f32::from_bits(magnitude), -f32::from_bits(magnitude)]);
    }

    let expected: Vec<_> = inputs
        .iter()
        .map(|&input| {
            let half = f64::from(input) * 0.5;
            assert!(f64::from(input).powi(2) < f64::from(f32::from_bits(1)) * 0.5);

            // Next F64 toward +infinity selects the certified side of a tie; it cannot
            // cross an F32 midpoint when x/2 is already an F32 grid point.
            let rounded = if input == 0.0 {
                input
            } else {
                half.next_up() as f32
            };

            if rounded == 0.0 { 0.0 } else { rounded }
        })
        .collect();

    let shapes = [vec![inputs.len()]];
    let oracle = super::evaluate_forward("gelu", &[inputs.clone()], &shapes, &[0]).unwrap();
    assert_eq!(oracle.uncertainty, vec![0.0; inputs.len()]);

    for (value, expected) in oracle.values.iter().zip(&expected) {
        assert_eq!((*value as f32).to_bits(), expected.to_bits());
    }

    for (isa, runtime) in isas(Threading::CallerOnly) {
        let actual = runtime.enter(|| {
            Tensor::from_slice(&inputs)
                .unwrap()
                .gelu(train_station::GeluApproximation::Erf)
                .unwrap()
                .to_vec::<f32>()
                .unwrap()
        });

        assert_eq!(
            actual
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            expected
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            "{isa}"
        );
        assert_eq!(
            score_forward("gelu", &[inputs.clone()], &shapes, &[0], &actual, None).status(),
            OracleStatus::Pass
        );

        println!(
            "Erf GELU {isa}: {} certified boundary lanes passed",
            inputs.len()
        );
    }

    for (input, wrong) in [
        (f32::from_bits(1), 0.0),
        (0.0, f32::from_bits(1)),
        (f32::from_bits(8), f32::from_bits(7)),
    ] {
        assert_eq!(
            score_forward("gelu", &[vec![input]], &[vec![1]], &[0], &[wrong], None).status(),
            OracleStatus::Fail
        );
    }

    assert_eq!(
        ulp_distance(f32::from_bits(1), 0.0, SignedZeroRule::Ignore),
        None
    );
    assert_eq!(ulp_distance(0.0, -0.0, SignedZeroRule::Exact), None);
}

#[test]
fn subnormal_certificate_preserves_tanh_and_unquantized_f64_estimates() {
    use crate::correctness::oracle::eval::evaluate_forward_f64;

    let inputs = [vec![
        f32::from_bits(1),
        -f32::from_bits(1),
        f32::from_bits(0x0100_0000),
    ]];
    let wide = [inputs[0].iter().copied().map(f64::from).collect::<Vec<_>>()];
    let shapes = [vec![3]];
    let tanh = super::evaluate_forward("gelu", &inputs, &shapes, &[1]).unwrap();

    assert_eq!(
        tanh,
        evaluate_forward_f64("gelu", &wide, &shapes, &[1]).unwrap()
    );

    let erf = super::evaluate_forward("gelu", &inputs, &shapes, &[0]).unwrap();
    let wide_erf = evaluate_forward_f64("gelu", &wide, &shapes, &[0]).unwrap();

    assert_eq!(wide_erf.values[0], wide[0][0] * 0.5);
    assert!(wide_erf.uncertainty[0] > 0.0);
    assert_eq!(erf.values[0] as f32, f32::from_bits(1));
    assert_eq!(erf.values[2], wide_erf.values[2]);
    assert_eq!(erf.uncertainty[2], wide_erf.uncertainty[2]);

    assert!(
        super::evaluate_forward("gelu", &[], &[], &[0])
            .unwrap()
            .values
            .is_empty()
    );
}

/// The 9 October kernel, as an f64 formula: it cancels once `1 + tanh(u)` or
/// `1 + erf(x / sqrt2)` approaches `1 - 1`.
fn cancelled_forward(kind: Kind, value: f64) -> f32 {
    let rounded = if kind.attributes[0] == 1 {
        let inner = 0.797_884_560_802_865_4 * (value + 0.044_715 * value * value * value);
        0.5 * value * (1.0 + inner.tanh())
    } else {
        0.5 * value * (1.0 + libm_erf(value / std::f64::consts::SQRT_2))
    };

    rounded as f32
}

fn cancelled_gradient(kind: Kind, value: f64, seed: f64) -> f32 {
    let slope = if kind.attributes[0] == 1 {
        let square = value * value;
        let inner = 0.797_884_560_802_865_4 * (value + 0.044_715 * square * value);
        let tanh_inner = inner.tanh();
        let left = 0.5 * (1.0 + tanh_inner);
        let sech_squared = 1.0 - tanh_inner * tanh_inner;
        let right = if sech_squared == 0.0 {
            0.0
        } else {
            0.5 * value * sech_squared * 0.797_884_560_802_865_4 * (1.0 + 3.0 * 0.044_715 * square)
        };

        left + right
    } else {
        let cdf = 0.5 * (1.0 + libm_erf(value / std::f64::consts::SQRT_2));
        let pdf = 0.398_942_280_401_432_7 * (-0.5 * value * value).exp();
        cdf + value * pdf
    };

    (seed * slope) as f32
}

/// Review points: `x = -6..-10` and the wrong-zero thresholds (Tanh near `-7.2`, Erf near `-8.375`).
const TAIL_POINTS: [f32; 9] = [-6.0, -7.0, -7.2, -7.25, -8.0, -8.375, -9.0, -10.0, -5.9];

/// A fault the real gates must catch: the cancelled form passes through `score_forward`
/// and `score_vjp` and is rejected, while the oracle's own rounded values pass.
#[test]
fn cancelled_form_fails_the_real_forward_and_vjp_gates_in_the_tail() {
    let inputs = TAIL_POINTS.to_vec();
    let shapes = [vec![inputs.len()]];
    let seeds = vec![1.0f32; inputs.len()];

    for kind in KINDS {
        let truth: Vec<f32> = oracle_forward(kind, &inputs)
            .iter()
            .map(|value| *value as f32)
            .collect();

        let accepted = score_forward(
            "gelu",
            std::slice::from_ref(&inputs),
            &shapes,
            &kind.attributes,
            &truth,
            None,
        );

        assert_eq!(accepted.status(), OracleStatus::Pass, "{}", kind.name);
        assert_eq!(accepted.max_ulp(), Some(0), "{}", kind.name);

        let cancelled: Vec<f32> = inputs
            .iter()
            .map(|value| cancelled_forward(kind, f64::from(*value)))
            .collect();
        let rejected = score_forward(
            "gelu",
            std::slice::from_ref(&inputs),
            &shapes,
            &kind.attributes,
            &cancelled,
            None,
        );

        assert_eq!(rejected.status(), OracleStatus::Fail, "{}", kind.name);
        assert!(rejected.max_ulp().unwrap_or(0) > FORWARD_MAX_ULP);

        let truth: Vec<f32> = oracle_gradient(kind, &inputs, &seeds)
            .iter()
            .map(|value| *value as f32)
            .collect();
        let accepted = score_vjp(
            "gelu",
            std::slice::from_ref(&inputs),
            &shapes,
            &kind.attributes,
            &seeds,
            &[Some(truth)],
            &[true],
        );

        assert_eq!(accepted.status(), OracleStatus::Pass, "{}", kind.name);

        let cancelled: Vec<f32> = inputs
            .iter()
            .map(|value| cancelled_gradient(kind, f64::from(*value), 1.0))
            .collect();
        let rejected = score_vjp(
            "gelu",
            std::slice::from_ref(&inputs),
            &shapes,
            &kind.attributes,
            &seeds,
            &[Some(cancelled)],
            &[true],
        );

        assert_eq!(rejected.status(), OracleStatus::Fail, "{}", kind.name);
        assert!(rejected.max_ulp().unwrap_or(0) > ELEMENTWISE_VJP_MAX_ULP);
    }

    // The wrong zero in particular: the cancelled Tanh form returns `-0` at -7.25 where the
    // true value is `-1.06e-16`, and the cancelled Erf form returns `0` at -8.375.
    let tanh = cancelled_forward(KINDS[0], -7.25);
    assert_eq!(tanh, 0.0);
    assert_ne!(oracle_forward(KINDS[0], &[-7.25])[0] as f32, 0.0);

    let erf = cancelled_forward(KINDS[1], -8.375);
    assert_eq!(erf, 0.0);
    assert_ne!(oracle_forward(KINDS[1], &[-8.375])[0] as f32, 0.0);
}
