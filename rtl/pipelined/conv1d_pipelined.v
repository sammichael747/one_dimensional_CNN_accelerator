// ============================================================================
// Module: conv1d_pipelined
// Description: Fully pipelined, unrolled 1D convolution accelerator.
//              N parallel multipliers -> pipelined adder tree -> ReLU.
//              Produces one output per clock cycle after initial fill.
//
// Pipeline stages (KERNEL_SIZE=5, TREE_DEPTH=3):
//   Stage 0: Parallel multiply + truncate (Q8.8 * Q8.8 -> Q8.8)
//   Stage 1: Adder tree level 0 — 5 values -> 3 values (2 pairs + 1 pass)
//   Stage 2: Adder tree level 1 — 3 values -> 2 values (1 pair + 1 pass)
//   Stage 3: Adder tree level 2 — 2 values -> 1 value
//   Stage 4: ReLU + output register
//
// Implementation note: the adder tree uses a flat register array with
// explicit indexing rather than generate loops, for maximum simulator
// compatibility and readability.
// ============================================================================

module conv1d_pipelined #(
    parameter KERNEL_SIZE = 5,
    parameter DATA_WIDTH  = 16
)(
    input  wire                    clk,
    input  wire                    rst_n,

    // Kernel loading interface
    input  wire signed [DATA_WIDTH-1:0] kernel_data,
    input  wire                    kernel_valid,
    input  wire                    kernel_last,

    // Streaming data interface
    input  wire signed [DATA_WIDTH-1:0] data_in,
    input  wire                    data_valid,

    // Output interface
    output wire signed [DATA_WIDTH-1:0] data_out,
    output wire                    output_valid
);

    // ========================================================================
    // Derived parameters
    // ========================================================================
    localparam TREE_DEPTH   = $clog2(KERNEL_SIZE);   // 3 for K=5
    localparam PIPE_LATENCY = 1 + TREE_DEPTH + 1;    // 5 for K=5

    // ========================================================================
    // Kernel register file
    // ========================================================================
    reg signed [DATA_WIDTH-1:0] kernel_regs [0:KERNEL_SIZE-1];
    reg [$clog2(KERNEL_SIZE):0] k_load_cnt;
    reg kernel_loaded;

    integer k;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            k_load_cnt    <= 0;
            kernel_loaded <= 1'b0;
            for (k = 0; k < KERNEL_SIZE; k = k + 1)
                kernel_regs[k] <= 16'sd0;
        end else if (!kernel_loaded && kernel_valid) begin
            kernel_regs[k_load_cnt] <= kernel_data;
            if (kernel_last)
                kernel_loaded <= 1'b1;
            else
                k_load_cnt <= k_load_cnt + 1;
        end
    end

    // ========================================================================
    // Input shift register (sliding window)
    // ========================================================================
    reg signed [DATA_WIDTH-1:0] shift_reg [0:KERNEL_SIZE-1];
    integer s;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            for (s = 0; s < KERNEL_SIZE; s = s + 1)
                shift_reg[s] <= 16'sd0;
        end else if (kernel_loaded && data_valid) begin
            for (s = KERNEL_SIZE-1; s > 0; s = s - 1)
                shift_reg[s] <= shift_reg[s-1];
            shift_reg[0] <= data_in;
        end
    end

    // ========================================================================
    // Pipeline Stage 0: Parallel multipliers with Q8.8 truncation
    // ========================================================================
    wire signed [31:0] full_product [0:KERNEL_SIZE-1];
    reg  signed [DATA_WIDTH-1:0] mult_reg [0:KERNEL_SIZE-1];

    genvar g;
    generate
        for (g = 0; g < KERNEL_SIZE; g = g + 1) begin : gen_mult
            assign full_product[g] = shift_reg[g] * kernel_regs[g];
        end
    endgenerate

    integer m;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            for (m = 0; m < KERNEL_SIZE; m = m + 1)
                mult_reg[m] <= 16'sd0;
        end else begin
            for (m = 0; m < KERNEL_SIZE; m = m + 1)
                mult_reg[m] <= full_product[m][23:8];  // Q16.16 -> Q8.8
        end
    end

    // ========================================================================
    // Pipeline Stages 1-3: Explicit pipelined adder tree
    //
    // For KERNEL_SIZE=5:
    //   Level 0 input:  [m0, m1, m2, m3, m4]  (5 values)
    //   Level 0 output: [m0+m1, m2+m3, m4]    (3 values)
    //   Level 1 output: [(m0+m1)+(m2+m3), m4]  (2 values)
    //   Level 2 output: [final_sum]             (1 value)
    //
    // We pad to nearest power of 2 (8) with zeros for a clean binary tree.
    // ========================================================================
    localparam PADDED = (1 << TREE_DEPTH);  // 8 for K=5

    // Level 0 inputs (padded)
    reg signed [DATA_WIDTH-1:0] tree_L0 [0:PADDED-1];

    // Level 1: PADDED/2 = 4 values
    reg signed [DATA_WIDTH-1:0] tree_L1 [0:(PADDED/2)-1];

    // Level 2: PADDED/4 = 2 values
    reg signed [DATA_WIDTH-1:0] tree_L2 [0:(PADDED/4)-1];

    // Level 3: PADDED/8 = 1 value (final sum)
    reg signed [DATA_WIDTH-1:0] tree_L3;

    integer t;

    // Stage 1: Copy multiplier outputs into L0 (with zero-padding)
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            for (t = 0; t < PADDED; t = t + 1)
                tree_L0[t] <= 16'sd0;
        end else begin
            for (t = 0; t < KERNEL_SIZE; t = t + 1)
                tree_L0[t] <= mult_reg[t];
            for (t = KERNEL_SIZE; t < PADDED; t = t + 1)
                tree_L0[t] <= 16'sd0;
        end
    end

    // Stage 2: Pairwise add L0 -> L1
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            for (t = 0; t < PADDED/2; t = t + 1)
                tree_L1[t] <= 16'sd0;
        end else begin
            for (t = 0; t < PADDED/2; t = t + 1)
                tree_L1[t] <= tree_L0[2*t] + tree_L0[2*t+1];
        end
    end

    // Stage 3: Pairwise add L1 -> L2
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            for (t = 0; t < PADDED/4; t = t + 1)
                tree_L2[t] <= 16'sd0;
        end else begin
            for (t = 0; t < PADDED/4; t = t + 1)
                tree_L2[t] <= tree_L1[2*t] + tree_L1[2*t+1];
        end
    end

    // Stage 4: Final add L2 -> L3
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n)
            tree_L3 <= 16'sd0;
        else
            tree_L3 <= tree_L2[0] + tree_L2[1];
    end

    // ========================================================================
    // Final stage: ReLU + output register
    // ========================================================================
    wire signed [DATA_WIDTH-1:0] relu_out;
    relu u_relu (
        .data_in (tree_L3),
        .data_out(relu_out)
    );

    reg signed [DATA_WIDTH-1:0] out_reg;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n)
            out_reg <= 16'sd0;
        else
            out_reg <= relu_out;
    end

    assign data_out = out_reg;

    // ========================================================================
    // Valid pipeline: tracks data_valid through all pipeline stages
    //   Stages: shift_reg(0) + mult_reg(1) + L0(2) + L1(3) + L2(4) + L3(5) + out(6)
    //   Total = 7 registers of delay for valid signal
    // ========================================================================
    localparam VALID_DELAY = 7;  // shift + mult + L0 + L1 + L2 + L3 + out_reg
    reg [VALID_DELAY-1:0] valid_pipe;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n)
            valid_pipe <= 0;
        else
            valid_pipe <= {valid_pipe[VALID_DELAY-2:0], (kernel_loaded & data_valid)};
    end

    assign output_valid = valid_pipe[VALID_DELAY-1];

endmodule
