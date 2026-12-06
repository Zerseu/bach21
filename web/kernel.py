"""The web page's one piece of WebAssembly: a matrix times a vector, four numbers at a time.

Composing a note means running the network's LSTM over the last 128 notes, and almost all of that time
goes into one operation: multiplying the 768 x 192 matrix of the LSTM by its current state, 128 times
per note. Written in plain JavaScript that takes about 18 ms per note; with WebAssembly's SIMD
instructions, which multiply and add four float32 numbers in one step, it takes about 2.4 ms, as fast as
NumPy in the GUI. Every current browser runs WebAssembly SIMD (Chrome and Edge since 2021, Firefox
since 2021, Safari since 2023).

There is no WebAssembly compiler in the project's environment, and a compiled file nobody can read
would be a black box in the repository. So this module writes the bytes of the WebAssembly module
itself, from the instructions below, which are spelled out with their names. It is the equivalent of
this text form (WAT):

    (module
      (import "env" "memory" (memory 1))
      (func (export "matvec") (param $w i32) (param $x i32) (param $y i32) (param $rows i32) (param $cols i32)
        ;; y[r] = sum over k of w[r * cols + k] * x[k], for r = 0 .. rows-1.
        ;; w, x and y are byte addresses in the memory; cols is a multiple of 8.
        ...))

The function keeps two sums of four lanes each (eight products per round), adds them, and adds the four
lanes as (lane 0 + lane 1) + (lane 2 + lane 3). The order of additions differs from NumPy's, so the
results differ from NumPy's in the last bits of a float32, about one part in ten million; the build and
the tests compare the network's scores with a tolerance for that.

    python web/kernel.py <file>      writes the module to a file (the build does this itself)
"""
import sys

# ----- the binary encoding (WebAssembly core specification, chapter 5)


def unsigned(value: int) -> bytes:
    """An unsigned integer as LEB128: seven bits per byte, the high bit set on all but the last."""
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def signed(value: int) -> bytes:
    """A signed integer as LEB128 (for i32.const)."""
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        done = (value == 0 and not byte & 0x40) or (value == -1 and byte & 0x40)
        out.append(byte if done else byte | 0x80)
        if done:
            return bytes(out)


def name(text: str) -> bytes:
    data = text.encode('utf-8')
    return unsigned(len(data)) + data


def vector(items: list[bytes]) -> bytes:
    return unsigned(len(items)) + b''.join(items)


def section(number: int, content: bytes) -> bytes:
    return bytes([number]) + unsigned(len(content)) + content


# Value types
I32 = 0x7F
V128 = 0x7B

# The instructions used, by name. SIMD instructions are 0xFD followed by their number as LEB128.
BLOCK, LOOP, END, BR, BR_IF = 0x02, 0x03, 0x0B, 0x0C, 0x0D
EMPTY = 0x40                                   # block type: the block leaves nothing on the stack
LOCAL_GET, LOCAL_SET = 0x20, 0x21
I32_CONST = 0x41
I32_GE_U, I32_LT_U = 0x4F, 0x49
I32_ADD, I32_MUL, I32_SHL = 0x6A, 0x6C, 0x74
F32_ADD = 0x92
F32_STORE = 0x38


def simd(number: int) -> bytes:
    return bytes([0xFD]) + unsigned(number)


V128_LOAD = 0           # v128.load memarg
V128_CONST = 12         # v128.const + 16 bytes
F32X4_EXTRACT_LANE = 31  # + lane index
F32X4_ADD = 228
F32X4_MUL = 230


def memarg(align_log2: int, offset: int) -> bytes:
    """Alignment (as a power of two; only a hint) and a constant offset added to the address."""
    return unsigned(align_log2) + unsigned(offset)


def get(index: int) -> bytes:
    return bytes([LOCAL_GET]) + unsigned(index)


def put(index: int) -> bytes:
    return bytes([LOCAL_SET]) + unsigned(index)


def const(value: int) -> bytes:
    return bytes([I32_CONST]) + signed(value)


# ----- the function

# Parameters and locals, by index.
W, X, Y, ROWS, COLS = 0, 1, 2, 3, 4      # parameters (all i32)
R, K, ROW, END_K = 5, 6, 7, 8            # i32 locals: row number, byte offset in the row, row address, row length
A, B = 9, 10                             # v128 locals: the two running sums


def matvec_body() -> bytes:
    zero = simd(V128_CONST) + bytes(16)
    load_w = lambda offset: get(ROW) + get(K) + bytes([I32_ADD]) + simd(V128_LOAD) + memarg(4, offset)
    load_x = lambda offset: get(X) + get(K) + bytes([I32_ADD]) + simd(V128_LOAD) + memarg(4, offset)
    lane = lambda number: get(A) + simd(F32X4_EXTRACT_LANE) + bytes([number])
    code = b''.join([
        bytes([BLOCK, EMPTY]),                                     # $done
        bytes([LOOP, EMPTY]),                                      # $rows
        #   if r >= rows: leave
        get(R), get(ROWS), bytes([I32_GE_U, BR_IF]), unsigned(1),
        #   a = b = 0; k = 0
        zero, put(A), zero, put(B), const(0), put(K),
        #   row = w + (r * cols) << 2; end = cols << 2
        get(W), get(R), get(COLS), bytes([I32_MUL]), const(2), bytes([I32_SHL, I32_ADD]), put(ROW),
        get(COLS), const(2), bytes([I32_SHL]), put(END_K),
        bytes([LOOP, EMPTY]),                                      # $cols
        #     a += w[row + k .. +4] * x[k .. +4]
        get(A), load_w(0), load_x(0), simd(F32X4_MUL), simd(F32X4_ADD), put(A),
        #     b += w[row + k + 16 bytes ..] * x[k + 16 bytes ..]
        get(B), load_w(16), load_x(16), simd(F32X4_MUL), simd(F32X4_ADD), put(B),
        #     k += 32 bytes; repeat while k < end
        get(K), const(32), bytes([I32_ADD]), put(K),
        get(K), get(END_K), bytes([I32_LT_U, BR_IF]), unsigned(0),
        bytes([END]),                                              # end $cols
        #   a += b; y[r] = (a0 + a1) + (a2 + a3)
        get(A), get(B), simd(F32X4_ADD), put(A),
        get(Y), get(R), const(2), bytes([I32_SHL, I32_ADD]),
        lane(0), lane(1), bytes([F32_ADD]), lane(2), lane(3), bytes([F32_ADD, F32_ADD]),
        bytes([F32_STORE]), memarg(2, 0),
        #   r += 1; next row
        get(R), const(1), bytes([I32_ADD]), put(R),
        bytes([BR]), unsigned(0),
        bytes([END]),                                              # end $rows
        bytes([END]),                                              # end $done
        bytes([END]),                                              # end of the function
    ])
    locals_ = vector([unsigned(4) + bytes([I32]), unsigned(2) + bytes([V128])])
    body = locals_ + code
    return unsigned(len(body)) + body


def module() -> bytes:
    """The whole WebAssembly module, as bytes."""
    function_type = bytes([0x60]) + vector([bytes([I32])] * 5) + vector([])
    return b''.join([
        b'\0asm', (1).to_bytes(4, 'little'),                               # magic number and version
        section(1, vector([function_type])),                                 # types
        section(2, vector([name('env') + name('memory') + bytes([0x02, 0x00]) + unsigned(1)])),  # memory import
        section(3, vector([unsigned(0)])),                                   # one function, of type 0
        section(7, vector([name('matvec') + bytes([0x00]) + unsigned(0)])),  # exported as "matvec"
        section(10, vector([matvec_body()])),                                # its code
    ])


if __name__ == '__main__':
    if len(sys.argv) != 2:
        sys.exit('usage: python web/kernel.py <file>')
    with open(sys.argv[1], 'wb') as file:
        file.write(module())
