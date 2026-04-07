#!/bin/bash
# ============================================================================
# Simulation script for 1D CNN Accelerator
# Usage: ./run_sim.sh [iterative|pipelined|all]
# Requires: Icarus Verilog (iverilog, vvp)
# ============================================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
RTL_COMMON="$PROJECT_DIR/rtl/common"
RTL_ITER="$PROJECT_DIR/rtl/iterative"
RTL_PIPE="$PROJECT_DIR/rtl/pipelined"
TB_DIR="$PROJECT_DIR/tb"
SIM_DIR="$PROJECT_DIR/sim"

mkdir -p "$SIM_DIR"

run_iterative() {
    echo "============================================================"
    echo "  Compiling & simulating: ITERATIVE architecture"
    echo "============================================================"
    iverilog -g2012 -Wall \
        -o "$SIM_DIR/conv1d_iterative_sim" \
        "$RTL_COMMON/relu.v" \
        "$RTL_COMMON/mac_unit.v" \
        "$RTL_ITER/conv1d_iterative.v" \
        "$TB_DIR/tb_conv1d_iterative.v"

    cd "$SIM_DIR"
    vvp conv1d_iterative_sim
    echo ""
    echo "Waveform: $SIM_DIR/tb_conv1d_iterative.vcd"
    echo ""
}

run_pipelined() {
    echo "============================================================"
    echo "  Compiling & simulating: PIPELINED architecture"
    echo "============================================================"
    iverilog -g2012 -Wall \
        -o "$SIM_DIR/conv1d_pipelined_sim" \
        "$RTL_COMMON/relu.v" \
        "$RTL_PIPE/conv1d_pipelined.v" \
        "$TB_DIR/tb_conv1d_pipelined.v"

    cd "$SIM_DIR"
    vvp conv1d_pipelined_sim
    echo ""
    echo "Waveform: $SIM_DIR/tb_conv1d_pipelined.vcd"
    echo ""
}

case "${1:-all}" in
    iterative) run_iterative ;;
    pipelined) run_pipelined ;;
    all)
        run_iterative
        echo ""
        run_pipelined
        ;;
    *)
        echo "Usage: $0 [iterative|pipelined|all]"
        exit 1
        ;;
esac
