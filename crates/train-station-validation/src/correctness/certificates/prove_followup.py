"""Independent exact-rational Pow proofs; no kernels, native outputs or libm oracle."""
from fractions import Fraction
from pathlib import Path
import argparse
import hashlib
import json
import sys

sys.set_int_max_str_digits(0)
PROOF_PROGRAM_PATH = 'crates/train-station-validation/src/correctness/certificates/prove_followup.py'
BASE_INVENTORY_SHA = '185efc3b1a85d8ddb09fdbb9130dec30850749689ecca38a2a7d7d1fd6e4975a'


def exact_float(bits):
    sign = -1 if bits >> 31 else 1
    exponent = (bits >> 23) & 255
    mantissa = bits & 0x7fffff
    assert exponent != 255
    if exponent:
        mantissa |= 1 << 23
        power = exponent - 150
    else:
        power = -149
    scale = Fraction(2 ** power) if power >= 0 else Fraction(1, 2 ** -power)
    return sign * mantissa * scale


def round_positive(value):
    assert value >= 0
    overflow = Fraction(2 ** 128 - 2 ** 103)
    if value >= overflow:
        return 0x7f800000
    if value >= exact_float(0x7f7fffff):
        return 0x7f7fffff
    low, high = 0, 0x7f7fffff
    while low < high:
        middle = (low + high + 1) // 2
        if exact_float(middle) <= value:
            low = middle
        else:
            high = middle - 1
    if exact_float(low) == value:
        return low
    midpoint = (exact_float(low) + exact_float(low + 1)) / 2
    if value < midpoint or (value == midpoint and low % 2 == 0):
        return low
    return low + 1


def chunks(value):
    text = str(value)
    return [text[index:index + 3072] for index in range(0, len(text), 3072)]


def certify_interval(lower, upper):
    assert 0 < lower <= upper
    rounded = round_positive(lower)
    assert rounded == round_positive(upper)
    assert 0 < rounded < 0x7f7fffff
    midpoint_lower = (exact_float(rounded - 1) + exact_float(rounded)) / 2
    midpoint_upper = (exact_float(rounded) + exact_float(rounded + 1)) / 2
    assert midpoint_lower < lower <= upper < midpoint_upper
    return rounded, {
        'magnitude_lower_chunks': chunks(lower),
        'magnitude_upper_chunks': chunks(upper),
        'lower_midpoint_chunks': chunks(midpoint_lower),
        'upper_midpoint_chunks': chunks(midpoint_upper),
        'strict_lower_margin_chunks': chunks(lower - midpoint_lower),
        'strict_upper_margin_chunks': chunks(midpoint_upper - upper),
        'strict_midpoint_separation': True,
    }


def logarithm_two():
    step = Fraction(1, 3)
    square = step * step
    term = step
    lower = Fraction(0)
    for index in range(24):
        lower += 2 * term / (2 * index + 1)
        term *= square
    remainder = 2 * term / (49 * (1 - square))
    return lower, lower + remainder


def positive_exponential(argument):
    assert 0 <= argument < 1
    term = Fraction(1)
    lower = term
    for index in range(1, 41):
        term *= argument / index
        lower += term
    first_omitted = term * argument / 41
    remainder = first_omitted / (1 - argument / 42)
    return lower, lower + remainder


def exponential_interval(argument):
    lower, upper = argument
    assert lower <= upper
    if lower == upper == 0:
        return Fraction(1), Fraction(1)
    if lower >= 0:
        return positive_exponential(lower)[0], positive_exponential(upper)[1]
    assert upper < 0
    positive_lower = positive_exponential(-upper)[0]
    positive_upper = positive_exponential(-lower)[1]
    return 1 / positive_upper, 1 / positive_lower


def scalar_point(tuple_bits, rounded, rule, basis):
    return {
        'gradient_slot': 0 if rule != 'positive-finite-exponent-rational-v1' else 1,
        'base_bits': f'{tuple_bits[0]:08x}',
        'exponent_bits': f'{tuple_bits[1]:08x}',
        'seed_bits': f'{tuple_bits[2]:08x}',
        'certified_rn_bits': f'{rounded:08x}',
        'proof_rule': rule,
        'basis': basis,
    }


def quarter_scaled(inventory):
    source = next(point for point in inventory['points'] if (
        point['base_bits'], point['exponent_bits'], point['seed_bits']
    ) == ('3e800000', 'c1700001', '3f800000'))
    lower = Fraction(''.join(source['magnitude_lower_chunks'])) / 4
    upper = Fraction(''.join(source['magnitude_upper_chunks'])) / 4
    rounded, bounds = certify_interval(lower, upper)
    point = scalar_point((0x3e800000, 0xc1700001, 0x3e800000),
                         rounded | 0x80000000, 'quarter-scaled-directed-base-v1',
                         'mathematical-rounded-value')
    point.update(bounds)
    point['method'] = 'Reviewed directed magnitude interval divided by exact Float seed scale 1/4; independent unique RN/midpoint checks'
    point['source_tuple'] = '3e800000/c1700001/3f800000'
    return point


def infinite_seed_points():
    factor_magnitude = Fraction(149, 2 ** 150)
    factor_rounded = round_positive(factor_magnitude)
    assert factor_rounded != 0 and factor_rounded < 0x7f800000
    assert factor_magnitude == (exact_float(factor_rounded) + exact_float(factor_rounded + 1)) / 2
    assert factor_rounded % 2 == 0
    assert Fraction(1, 2 ** 150) < factor_magnitude < Fraction(2 ** 128 - 2 ** 103)
    points = []
    for seed in [0x7f800000, 0xff800000]:
        rounded = seed ^ 0x80000000
        point = scalar_point((0x40000000, 0xc3150000, seed), rounded,
                             'exact-dyadic-base-infinite-seed-v1',
                             'declared-factor-seed-class')
        point.update({
            'method': 'Exact original factor -149*2^-150; ties-to-even Float factor is finite negative nonzero; existing staged Float-factor-before-nonfinite-seed declaration',
            'canonical_factor_chunks': chunks(-factor_magnitude),
            'factor_rn_bits': f'{factor_rounded | 0x80000000:08x}',
            'factor_rounding': 'exact midpoint; even lower magnitude encoding selected',
            'declared_policy': 'pow-base-f32-factor-class-before-seed-v1',
            'canonical_product_class': 'negative_infinity' if seed == 0x7f800000 else 'positive_infinity',
            'canonical_ideal_disclosure': 'Nonfinite seed supplies an extended class, not a finite ideal-real derivative value.',
            'factor_finite_negative_nonzero': True,
            'strict_class_sign': True,
        })
        points.append(point)
    return points


def exponent_points(logarithm):
    logarithm_lower, logarithm_upper = logarithm
    points = []
    for exponent in [0x41fdffff, 0x41fe0000, 0x41fe0001]:
        delta = exact_float(exponent) - Fraction(127, 4)
        arguments = [4 * delta * logarithm_lower, 4 * delta * logarithm_upper]
        power_lower, power_upper = exponential_interval((min(arguments), max(arguments)))
        lower = 2 ** 127 * power_lower * logarithm_lower
        upper = 2 ** 127 * power_upper * logarithm_upper
        rounded, bounds = certify_interval(lower, upper)
        for seed in [0x3e800000, 0xbe800000]:
            sign = seed & 0x80000000
            point = scalar_point((0x41800000, exponent, seed), rounded | sign,
                                 'positive-finite-exponent-rational-v1',
                                 'mathematical-rounded-value')
            point.update(bounds)
            point['exact_original_exponent_chunks'] = chunks(exact_float(exponent))
            point['exact_delta_chunks'] = chunks(delta)
            point['method'] = 'x16, signed quarter seed: signed 2^127*exp(4*delta*ln2)*ln2; exact rational atanh24 ln2 and Taylor40/geometric exp remainder; inverse bounds for negative delta'
            point['factor_and_product_positive_finite'] = True
            points.append(point)
    return points


def critical_rounding_controls():
    maximum = exact_float(0x7f7fffff)
    overflow = Fraction(2 ** 128 - 2 ** 103)
    half_minimum = Fraction(1, 2 ** 150)
    cases = [
        ('Float maximum', maximum, 0x7f7fffff),
        ('above maximum below overflow threshold', (maximum + overflow) / 2, 0x7f7fffff),
        ('below overflow threshold', overflow - Fraction(1, 2), 0x7f7fffff),
        ('at overflow threshold', overflow, 0x7f800000),
        ('below half minsub', half_minimum - Fraction(1, 2 ** 200), 0),
        ('half minsub ties even zero', half_minimum, 0),
        ('above half minsub', half_minimum + Fraction(1, 2 ** 200), 1),
        ('one-and-half minsub ties even two', 3 * half_minimum, 2),
        ('two-and-half minsub ties even two', 5 * half_minimum, 2),
    ]
    results = []
    for name, value, expected in cases:
        actual = round_positive(value)
        assert actual == expected, name
        results.append({'name': name, 'exact_input_chunks': chunks(value),
                        'rn_bits': f'{actual:08x}', 'status': 'pass'})
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--base-inventory', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    source = args.base_inventory.read_bytes()
    assert hashlib.sha256(source).hexdigest() == BASE_INVENTORY_SHA
    inventory = json.loads(source)
    controls = critical_rounding_controls()
    logarithm = logarithm_two()
    assert 0 < logarithm[0] <= logarithm[1] < 1
    points = [quarter_scaled(inventory)] + infinite_seed_points() + exponent_points(logarithm)
    assert len(points) == 9
    program = Path(__file__).read_bytes()
    result = {
        'kind': 'independent-pow-followup-proof-inventory-v1',
        'review_status': 'proof executed; awaiting parent review before authority activation',
        'semantic_versions': ['pow@1.0.0', 'pow_scalar@1.0.0'],
        'base_inventory': {'path': str(args.base_inventory), 'bytes': len(source), 'sha256': BASE_INVENTORY_SHA},
        'proof_program': {'path': PROOF_PROGRAM_PATH, 'bytes': len(program), 'sha256': hashlib.sha256(program).hexdigest()},
        'ln2': {'lower_chunks': chunks(logarithm[0]), 'upper_chunks': chunks(logarithm[1]),
                'method': 'ln2 = 2*atanh(1/3);24 terms; omitted positive tail <=2*(1/3)^49/(49*(1-1/9))'},
        'critical_rounding_controls': controls,
        'points': points,
        'scope': 'Nine new exact slot+tuple proofs only; actual candidate/native outputs are absent. Reviewed RN/class alone does not certify a raw baseline error.',
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    for point in points:
        print(point['gradient_slot'], point['base_bits'], point['exponent_bits'], point['seed_bits'], point['certified_rn_bits'], point['basis'])
    output = args.output.read_bytes()
    print('critical rounding controls', len(controls), 'PASS')
    print('artifact', len(output), hashlib.sha256(output).hexdigest())
    print('program', len(program), hashlib.sha256(program).hexdigest())


if __name__ == '__main__':
    main()
