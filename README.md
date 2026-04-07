# 1D CNN Accelerator — Iterative vs. Pipelined

Hardware accelerator for 1D convolution with Q8.8 fixed-point arithmetic and
ReLU activation. Designed as an inference building block for CNN-LSTM
time-series models (e.g., sleep apnea detection from physiological signals).

## Project Structure

```
cnn_accelerator/
├── rtl/
│   ├── common/
│   │   ├── mac_unit.v       # Multiply-Accumulate unit (Q8.8)
│   │   └── relu.v           # ReLU activation (sign-bit mux)
│   ├── iterative/
│   │   └── conv1d_iterative.v   # FSM-based, single-MAC architecture
│   └── pipelined/
│       └── conv1d_pipelined.v   # Unrolled parallel multipliers + adder tree
├── tb/
│   ├── tb_conv1d_iterative.v    # 5 test cases, hand-verified golden values
│   └── tb_conv1d_pipelined.v    # 8 golden outputs + throughput check
├── sim/
│   └── run_sim.sh               # Icarus Verilog compile & simulate
└── README.md
```

## Data Format: Q8.8 Fixed-Point

| Field    | Bits   | Description              |
|----------|--------|--------------------------|
| Sign     | [15]   | 1 = negative             |
| Integer  | [14:8] | 7-bit unsigned magnitude |
| Fraction | [7:0]  | 8-bit fractional part    |

Range: −128.0 to +127.99609375, Resolution: 1/256 ≈ 0.00390625

**MAC operation:** Q8.8 × Q8.8 → Q16.16 (32-bit), then truncate bits [23:8]
back to Q8.8 before accumulation. This prevents bit-growth while preserving
the fractional precision across multiply-accumulate chains.

## Architecture Comparison

### Version 1: Iterative (Low Area)

```
                    ┌─────────┐
  data_in ─────────▶│  Shift  │
                    │ Register│
                    └────┬────┘
                         │ mux (tap_idx selects)
                    ┌────▼────┐
  kernel[tap_idx] ──▶│  MAC    │──▶ acc
                    │ (single)│
                    └────┬────┘
                         │ (after N cycles)
                    ┌────▼────┐
                    │  ReLU   │──▶ data_out
                    └─────────┘
```

- **Resources:** 1 multiplier, 1 adder, N+1 registers
- **Latency:** N+1 cycles per output (1 clear + N MAC + 1 output)
- **FSM states:** IDLE → LOAD_KERNEL → FILL → COMPUTE → OUTPUT → COMPUTE ...
- **Key detail:** MAC `clr_acc` and `en` are driven combinationally so both
  can assert on the same cycle (tap 0), performing clear-then-accumulate
  in a single clock edge.

### Version 2: Pipelined (High Throughput)

```
  shift_reg[0] ──▶ ×kernel[0] ──┐
  shift_reg[1] ──▶ ×kernel[1] ──┤    ┌───────┐
  shift_reg[2] ──▶ ×kernel[2] ──┼───▶│ Adder │──▶ ReLU ──▶ data_out
  shift_reg[3] ──▶ ×kernel[3] ──┤    │ Tree  │
  shift_reg[4] ──▶ ×kernel[4] ──┘    └───────┘
       │                │               │           │
   [Pipeline Reg]  [Pipeline Reg]  [Pipeline Regs] [Reg]
```

- **Resources:** N multipliers, N−1 adders (tree), pipeline registers
- **Latency:** 1 + ⌈log₂N⌉ + 1 cycles (initial fill), then 1 output/cycle
- **Throughput:** 1 output per clock cycle (fully pipelined)
- **Valid tracking:** Shift register propagates `data_valid` through the
  pipeline so `output_valid` asserts at exactly the right cycle.

### Expected Synthesis Comparison (KERNEL_SIZE=5)

| Metric           | Iterative      | Pipelined       |
|------------------|----------------|-----------------|
| Multipliers/DSPs | 1              | 5               |
| Adders           | 1              | 4 (tree)        |
| Throughput       | 1/(N+1) out/clk| 1 out/clk       |
| Latency (cycles) | N+1 = 6        | 5 (pipeline fill)|
| F_max            | Higher (short path)| Lower (tree depth) |
| Area (LUT)       | Minimal        | ~5× larger      |
| Power            | Lower          | Higher          |

## Simulation

### Prerequisites
- [Icarus Verilog](http://iverilog.icarus.com/) (`iverilog`, `vvp`)
- Optional: GTKWave for waveform viewing

### Running

```bash
# Both architectures
./sim/run_sim.sh all

# Individual
./sim/run_sim.sh iterative
./sim/run_sim.sh pipelined
```

### Test Kernel & Input

Both testbenches use the same kernel `[1.0, 0.5, 0.25, 1.0, 2.0]` and
verify against hand-computed golden values in Q8.8 hex notation.

**Iterative tests (5):**
1. All-ones window → 4.75 (0x04C0)
2. Sliding window +2.0 → 5.75 (0x05C0)
3. Sliding window +3.0 → 7.25 (0x0740)
4. All-negative flush → ReLU clamp to 0
5. Mixed positive/negative → 3.5 (0x0380)

**Pipelined tests (8):**
Golden reference for 12-sample stream with 8 verified output windows,
plus throughput assertion (12 outputs from 12 inputs = 1 out/cycle).

## Interface

Both modules share the same port interface for drop-in comparison:

```verilog
module conv1d_xxx #(
    parameter KERNEL_SIZE = 5,
    parameter DATA_WIDTH  = 16
)(
    input  clk, rst_n,

    // Kernel loading (tap-by-tap)
    input  signed [15:0] kernel_data,
    input  kernel_valid, kernel_last,

    // Streaming data
    input  signed [15:0] data_in,
    input  data_valid,

    // Output
    output signed [15:0] data_out,
    output output_valid
);
```

## Parameterization

Change `KERNEL_SIZE` to match your CNN layer's filter length. Both
architectures scale automatically:
- Iterative: latency grows linearly (N+1 cycles)
- Pipelined: adder tree depth grows logarithmically, multiplier count linearly
