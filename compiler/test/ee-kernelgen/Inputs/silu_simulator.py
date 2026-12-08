"""Runs ee_silu and ee_sigmoid_gate from ee-kernelgen's assembly and
compares them with the C reference.

The generated sigmoid kernels have no host lowering (they are built in
esppie, not linalg), so this test runs their assembly instead: a small
interpreter for the instructions they use, on buffers of inputs, against
the C reference (ref_expf / ref_sigmoidf / ref_siluf) written out in Python. Every
output has to be the same bits. ee_sigmoid_gate runs with separate output
and gate arrays, and with the two the same (a SiLU).

It checks the kernel's wiring, not the FPU: the schedule, the registers,
the constants, the loop and the branch-free rewrite. Both sides share one
model of the float operations (products exact in double, then rounded to
float). The divide steps run symbolically: at divn.s, the tree of steps
that led to it must be exactly the ROM's __divsf3 sequence on the same
numerator and denominator, and only then does it become their quotient.

usage: silu_simulator.py <ee_kernels.S>     exits 1 on any mismatch
"""
import ctypes
import math
import random
import struct
import sys


def to_float(value):
    """Rounds a Python float to the nearest float32 (overflow to inf)."""
    return ctypes.c_float(value).value


def bits_of(value):
    return struct.unpack('<I', struct.pack('<f', value))[0]


def float_of(bits):
    return struct.unpack('<f', struct.pack('<I', bits & 0xffffffff))[0]


def signed(bits):
    bits &= 0xffffffff
    return bits - (1 << 32) if bits & 0x80000000 else bits


def multiply_add(accumulator, multiplicand, multiplier):
    """madd.s, for both sides: the product is exact in double."""
    return to_float(accumulator + multiplicand * multiplier)


def divide(numerator, denominator):
    """The correctly rounded quotient the ROM sequence returns."""
    return to_float(numerator / denominator)


def truncate(value):
    """trunc.s ..., 0: toward zero, saturating."""
    if value != value:
        return 0
    if value >= 2.0 ** 31:
        return 2 ** 31 - 1
    if value < -2.0 ** 31:
        return -2 ** 31
    return int(math.trunc(value))


class DivideStep:
    """The result of one divide step, as the tree of steps it came from."""

    def __init__(self, mnemonic, operands):
        self.mnemonic = mnemonic
        self.operands = operands

    def key(self):
        return (self.mnemonic,) + tuple(operand_key(operand) for operand in self.operands)


def operand_key(operand):
    if isinstance(operand, DivideStep):
        return operand.key()
    return ('float', bits_of(operand))


def find_step(operands, mnemonic):
    """The first step called `mnemonic` among `operands` and their trees."""
    for operand in operands:
        if isinstance(operand, DivideStep):
            if operand.mnemonic == mnemonic:
                return operand
            found = find_step(operand.operands, mnemonic)
            if found is not None:
                return found
    return None


# The ROM's __divsf3 (0x40056124): numerator in f1, denominator in f2, up
# to the divn.s f0, f2, f6 that ends it.
ROM_DIVIDE = """div0.s f3, f2
nexp01.s f4, f2
const.s f5, 1
maddn.s f5, f4, f3
mov.s f6, f3
mov.s f7, f2
nexp01.s f2, f1
maddn.s f6, f5, f6
const.s f5, 1
const.s f0, 0
neg.s f8, f2
maddn.s f5, f4, f6
maddn.s f0, f8, f3
mkdadj.s f7, f1
maddn.s f6, f5, f6
maddn.s f8, f4, f0
const.s f3, 1
maddn.s f3, f4, f6
maddn.s f0, f8, f6
neg.s f2, f2
maddn.s f6, f3, f6
maddn.s f2, f4, f0
addexpm.s f0, f7
addexp.s f6, f7"""


def parse(line):
    """'maddn.s f5, f4, f3' -> ('maddn.s', ['f5', 'f4', 'f3'])."""
    mnemonic, _, rest = line.partition(' ')
    return mnemonic, [operand.strip() for operand in rest.split(',')] if rest else []


def register_number(name):
    return int(name[1:])


class Machine:
    """The a and f registers and memory, and the instructions ee_silu uses."""

    def __init__(self, memory):
        self.a = [0] * 16
        self.f = [0.0] * 16
        self.memory = memory

    def run(self, lines, arguments):
        labels = {line[:-1]: index for index, line in enumerate(lines) if line.endswith(':')}
        for number, argument in enumerate(arguments, start=2):
            self.a[number] = argument
        index, loop = 0, None
        while True:
            if loop is not None and index == loop['end']:
                loop['left'] -= 1
                if loop['left'] > 0:
                    index = loop['start']
                    continue
                loop = None
            line = lines[index]
            index += 1
            if line.endswith(':') or line.startswith('entry'):
                continue
            mnemonic, operands = parse(line)
            if mnemonic == 'retw':
                return
            if mnemonic == 'loopnez':
                iterations = self.a[register_number(operands[0])]
                if iterations == 0:
                    index = labels[operands[1]] + 1
                else:
                    loop = {'start': index, 'end': labels[operands[1]], 'left': iterations}
                continue
            self.execute(mnemonic, operands)

    def execute(self, mnemonic, operands):
        handler = INSTRUCTIONS.get(mnemonic)
        if handler is None:
            raise ValueError('the simulator has no ' + mnemonic)
        handler(self, [register_number(o) if o[0] in 'af' and o[1:].isdigit() else int(o)
                       for o in operands])

    # Address registers.
    def movi(self, o):
        self.a[o[0]] = o[1] & 0xffffffff

    def slli(self, o):
        self.a[o[0]] = (self.a[o[1]] << o[2]) & 0xffffffff

    def add(self, o):
        self.a[o[0]] = (self.a[o[1]] + self.a[o[2]]) & 0xffffffff

    def addi(self, o):
        self.a[o[0]] = (self.a[o[1]] + o[2]) & 0xffffffff

    def bitwise_and(self, o):
        self.a[o[0]] = self.a[o[1]] & self.a[o[2]]

    def subtract(self, o):
        self.a[o[0]] = (self.a[o[1]] - self.a[o[2]]) & 0xffffffff

    def move_if_negative(self, o):
        if signed(self.a[o[2]]) < 0:
            self.a[o[0]] = self.a[o[1]]

    def minimum(self, o):
        self.a[o[0]] = min(signed(self.a[o[1]]), signed(self.a[o[2]])) & 0xffffffff

    def l32i(self, o):
        self.a[o[0]] = self.memory[(self.a[o[1]] + o[2]) // 4]

    # Floats.
    def lsi(self, o):
        self.f[o[0]] = float_of(self.memory[(self.a[o[1]] + o[2]) // 4])

    def ssi(self, o):
        value = self.f[o[0]]
        assert not isinstance(value, DivideStep), 'stored an unfinished divide'
        self.memory[(self.a[o[1]] + o[2]) // 4] = bits_of(value)

    def wfr(self, o):
        self.f[o[0]] = float_of(self.a[o[1]])

    def mul_s(self, o):
        self.f[o[0]] = to_float(self.f[o[1]] * self.f[o[2]])

    def add_s(self, o):
        self.f[o[0]] = to_float(self.f[o[1]] + self.f[o[2]])

    def sub_s(self, o):
        self.f[o[0]] = to_float(self.f[o[1]] - self.f[o[2]])

    def madd_s(self, o):
        self.f[o[0]] = multiply_add(self.f[o[0]], self.f[o[1]], self.f[o[2]])

    def const_s(self, o):
        assert o[1] in (0, 1), 'only const.s 0 and 1 are modelled'
        self.f[o[0]] = float(o[1])

    def trunc_s(self, o):
        assert o[2] == 0
        self.a[o[0]] = truncate(self.f[o[1]]) & 0xffffffff

    def float_s(self, o):
        assert o[2] == 0
        self.f[o[0]] = to_float(float(signed(self.a[o[1]])))

    def movgez_s(self, o):
        if signed(self.a[o[2]]) >= 0:
            self.f[o[0]] = self.f[o[1]]

    def mov_s(self, o):
        self.f[o[0]] = self.f[o[1]]

    # The divide's steps, kept as trees.
    def neg_s(self, o):
        self.f[o[0]] = DivideStep('neg.s', [self.f[o[1]]])

    def divide_step(self, mnemonic, o, tied):
        sources = [self.f[o[0]]] if tied else []
        sources += [self.f[number] for number in o[1:]]
        self.f[o[0]] = DivideStep(mnemonic, sources)

    def div0_s(self, o):
        self.divide_step('div0.s', o, tied=False)

    def nexp01_s(self, o):
        self.divide_step('nexp01.s', o, tied=False)

    def maddn_s(self, o):
        self.divide_step('maddn.s', o, tied=True)

    def mkdadj_s(self, o):
        self.divide_step('mkdadj.s', o, tied=True)

    def addexp_s(self, o):
        self.divide_step('addexp.s', o, tied=True)

    def addexpm_s(self, o):
        self.divide_step('addexpm.s', o, tied=True)

    def divn_s(self, o):
        operands = [self.f[o[0]], self.f[o[1]], self.f[o[2]]]
        denominator = find_step(operands, 'div0.s').operands[0]
        numerator = find_step(operands, 'mkdadj.s').operands[1]
        got = DivideStep('divn.s', operands).key()
        assert got == rom_divide_tree(numerator, denominator), \
            'the divide is not the ROM sequence'
        self.f[o[0]] = divide(numerator, denominator)


INSTRUCTIONS = {
    'movi': Machine.movi, 'slli': Machine.slli, 'add': Machine.add, 'addi': Machine.addi,
    'and': Machine.bitwise_and, 'min': Machine.minimum, 'sub': Machine.subtract,
    'movltz': Machine.move_if_negative, 'l32i': Machine.l32i,
    'lsi': Machine.lsi, 'ssi': Machine.ssi, 'wfr': Machine.wfr, 'mul.s': Machine.mul_s,
    'add.s': Machine.add_s, 'sub.s': Machine.sub_s, 'madd.s': Machine.madd_s,
    'const.s': Machine.const_s, 'trunc.s': Machine.trunc_s, 'float.s': Machine.float_s,
    'movgez.s': Machine.movgez_s, 'mov.s': Machine.mov_s, 'neg.s': Machine.neg_s,
    'div0.s': Machine.div0_s, 'nexp01.s': Machine.nexp01_s, 'maddn.s': Machine.maddn_s,
    'mkdadj.s': Machine.mkdadj_s, 'addexp.s': Machine.addexp_s,
    'addexpm.s': Machine.addexpm_s, 'divn.s': Machine.divn_s,
}


def rom_divide_tree(numerator, denominator):
    """The tree divn.s sees when the ROM sequence divides these two."""
    machine = Machine(memory=[])
    machine.f[1], machine.f[2] = numerator, denominator
    for line in ROM_DIVIDE.splitlines():
        machine.execute(*parse(line))
    return DivideStep('divn.s', [machine.f[0], machine.f[2], machine.f[6]]).key()


def reference_exp_parts(y):
    """ref_expf(y) as (p, 2^k), or (None, the value it returns early)."""
    if y > 88.0:
        return None, 3.4028235e38
    if y < -88.0:
        return None, 0.0
    z = to_float(y * to_float(1.44269504))
    k = truncate(to_float(z + (0.5 if z >= 0.0 else -0.5)))
    fraction = to_float(z - float(k))
    p = multiply_add(to_float(0.0096181), fraction, to_float(0.0013333))
    p = multiply_add(to_float(0.0555041), fraction, p)
    p = multiply_add(to_float(0.2402265), fraction, p)
    p = multiply_add(to_float(0.6931472), fraction, p)
    p = multiply_add(1.0, fraction, p)
    return p, float_of(((k + 127) << 23) & 0xffffffff)


def reference_sigmoid(gate):
    """ref_sigmoidf as the C compiles it: 1 + e fused for gate >= 0, not below."""
    if gate >= 0.0:
        p, scale = reference_exp_parts(-gate)
        denominator = multiply_add(1.0, p, scale) if p is not None else to_float(1.0 + scale)
        return divide(1.0, denominator)
    p, scale = reference_exp_parts(gate)
    e = to_float(p * scale) if p is not None else scale
    return divide(e, to_float(e + 1.0))


def reference_multiply(value, gate):
    """value * ref_sigmoidf(gate); ref_siluf(x) is reference_multiply(x, x)."""
    return to_float(value * reference_sigmoid(gate))


def test_inputs(seed):
    special = [0.0, -0.0, 1.0, -1.0, 0.5, -0.5, 88.0, -88.0, 87.99, -87.99, 88.01, -88.01,
               100.0, -100.0, 1e30, -1e30, 3.4e38, -3.4e38, math.inf, -math.inf, math.nan,
               1e-8, -1e-8, 1e-40, -1e-40, 1e-45, -1e-45]
    generator = random.Random(seed)
    spread = [generator.gauss(0.0, 3.0) for _ in range(3000)]
    spread += [generator.gauss(0.0, 40.0) for _ in range(500)]
    spread += [generator.uniform(-90.0, 90.0) for _ in range(500)]
    values = special + spread
    if seed != 1:
        generator.shuffle(values)           # a different gate for each value
    return [to_float(value) for value in values]


def function_lines(text, name):
    body = text[text.index(name + ':'):text.index('.size ' + name)]
    return [line.strip() for line in body.splitlines() if line.strip()]


def same_bits(want, got_bits):
    got = float_of(got_bits)
    return got_bits == bits_of(want) or (want != want and got != got)


def report(name, count, value, gate, got_bits, want):
    print(f'{name} count {count}, value {value!r}, gate {gate!r}: '
          f'got {float_of(got_bits)!r}, reference {want!r}')


def check_silu(lines, inputs):
    """ee_silu(data, count) in place."""
    mismatches = 0
    for count in COUNTS(inputs):
        memory = [bits_of(value) for value in inputs[:count]]
        Machine(memory).run(lines, [0, count])
        for value, bits in zip(inputs[:count], memory):
            want = reference_multiply(value, value)
            if not same_bits(want, bits):
                mismatches += 1
                report('ee_silu', count, value, value, bits, want)
    return mismatches


# Where ee_sigmoid_gate's output (which is also the value) and gate start,
# in words, for n elements per array: separate, or the same array.
LAYOUTS = {
    'separate': (0, 1),
    'gate is output': (0, 0),
}


def check_sigmoid_gate(lines, values, gates):
    """ee_sigmoid_gate(output, gate, count): output[i] *= sigmoid(gate[i])."""
    mismatches = 0
    for layout, (output_at, gate_at) in LAYOUTS.items():
        for count in COUNTS(values):
            memory = [0] * (2 * count)
            for index in range(count):
                memory[gate_at * count + index] = bits_of(gates[index])
                memory[output_at * count + index] = bits_of(values[index])
            value_in = [float_of(memory[output_at * count + i]) for i in range(count)]
            gate_in = [float_of(memory[gate_at * count + i]) for i in range(count)]
            Machine(memory).run(lines, [4 * output_at * count, 4 * gate_at * count, count])
            for index in range(count):
                want = reference_multiply(value_in[index], gate_in[index])
                bits = memory[output_at * count + index]
                if not same_bits(want, bits):
                    mismatches += 1
                    report('ee_sigmoid_gate (' + layout + ')', count, value_in[index],
                           gate_in[index], bits, want)
    return mismatches


def COUNTS(inputs):  # noqa: N802 - reads as the constant it stands for
    """1 runs only the prologue and epilogue (no loop iterations)."""
    return (1, 2, 3, 7, len(inputs))


def main():
    text = open(sys.argv[1]).read()
    inputs = test_inputs(seed=1)
    silu_mismatches = check_silu(function_lines(text, 'ee_silu'), inputs)
    print(f'ee_silu: {len(inputs)} inputs, {silu_mismatches} mismatches')
    gate_mismatches = check_sigmoid_gate(
        function_lines(text, 'ee_sigmoid_gate'), inputs, test_inputs(seed=2))
    print(f'ee_sigmoid_gate: {len(inputs)} inputs x {len(LAYOUTS)} layouts, '
          f'{gate_mismatches} mismatches')
    return 1 if silu_mismatches or gate_mismatches else 0


if __name__ == '__main__':
    sys.exit(main())
