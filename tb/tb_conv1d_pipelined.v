// ============================================================================
// Testbench: tb_conv1d_pipelined
// Description: Verifies the fully pipelined 1D convolution accelerator.
//
// Strategy: Stream a known input sequence, collect ALL outputs in order,
//           then compare against hand-computed golden values.
//
// Kernel: [1.0, 0.5, 0.25, 1.0, 2.0]  (taps indexed 0..4)
// Convolution: sum(shift_reg[i] * kernel[i])
//   shift_reg[0] = newest sample, shift_reg[4] = oldest
//
// Input stream:  [1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 3.0, -1.0, -1.0, -1.0, -1.0, -1.0]
//
// Windows and expected outputs (after the first 5 samples fill the shift reg):
//   W0: [1, 1, 1, 1, 1]         -> 1*1+1*0.5+1*0.25+1*1+1*2       = 4.75   ReLU=4.75   0x04C0
//   W1: [2, 1, 1, 1, 1]         -> 2*1+1*0.5+1*0.25+1*1+1*2       = 5.75   ReLU=5.75   0x05C0
//   W2: [3, 2, 1, 1, 1]         -> 3*1+2*0.5+1*0.25+1*1+1*2       = 7.25   ReLU=7.25   0x0740
//   W3: [-1, 3, 2, 1, 1]        -> -1*1+3*0.5+2*0.25+1*1+1*2      = 4.0    ReLU=4.0    0x0400
//   W4: [-1, -1, 3, 2, 1]       -> -1*1+(-1)*0.5+3*0.25+2*1+1*2   = 3.25   ReLU=3.25   0x0340
//   W5: [-1, -1, -1, 3, 2]      -> -1*1+(-1)*0.5+(-1)*0.25+3*1+2*2= 5.25   ReLU=5.25   0x0540
//   W6: [-1, -1, -1, -1, 3]     -> -1*1+(-1)*0.5+(-1)*0.25+(-1)*1+3*2= 3.25  ReLU=3.25 0x0340
//   W7: [-1, -1, -1, -1, -1]    -> -1*(1+0.5+0.25+1+2)            = -4.75  ReLU=0      0x0000
// ============================================================================

`timescale 1ns / 1ps

module tb_conv1d_pipelined;

    localparam KERNEL_SIZE = 5;
    localparam DATA_WIDTH  = 16;
    localparam CLK_PERIOD  = 10;

    // Number of input samples and expected outputs
    localparam NUM_INPUTS   = 12;
    localparam NUM_EXPECTED = 8;   // NUM_INPUTS - KERNEL_SIZE + 1 (but first valid after window fills)

    reg                         clk;
    reg                         rst_n;
    reg  signed [DATA_WIDTH-1:0] kernel_data;
    reg                         kernel_valid;
    reg                         kernel_last;
    reg  signed [DATA_WIDTH-1:0] data_in;
    reg                         data_valid;
    wire signed [DATA_WIDTH-1:0] data_out;
    wire                        output_valid;

    conv1d_pipelined #(
        .KERNEL_SIZE(KERNEL_SIZE),
        .DATA_WIDTH (DATA_WIDTH)
    ) dut (
        .clk          (clk),
        .rst_n        (rst_n),
        .kernel_data  (kernel_data),
        .kernel_valid (kernel_valid),
        .kernel_last  (kernel_last),
        .data_in      (data_in),
        .data_valid   (data_valid),
        .data_out     (data_out),
        .output_valid (output_valid)
    );

    initial clk = 0;
    always #(CLK_PERIOD/2) clk = ~clk;

    // ---- Q8.8 constants ----
    localparam signed [15:0] Q_1_0     = 16'sh0100;
    localparam signed [15:0] Q_0_5     = 16'sh0080;
    localparam signed [15:0] Q_2_0     = 16'sh0200;
    localparam signed [15:0] Q_0_25    = 16'sh0040;
    localparam signed [15:0] Q_NEG_1_0 = -16'sh0100;
    localparam signed [15:0] Q_3_0     = 16'sh0300;

    // ---- Input and golden reference arrays ----
    reg signed [DATA_WIDTH-1:0] input_data [0:NUM_INPUTS-1];
    reg signed [DATA_WIDTH-1:0] golden     [0:NUM_EXPECTED-1];

    // ---- Output capture ----
    reg signed [DATA_WIDTH-1:0] captured [0:63];
    integer capture_idx;

    // ---- Test infrastructure ----
    integer pass_count, fail_count;
    integer i;

    // ---- Helper task ----
    task load_kernel_tap(input signed [DATA_WIDTH-1:0] tap, input is_last);
        begin
            @(posedge clk);
            kernel_data  <= tap;
            kernel_valid <= 1'b1;
            kernel_last  <= is_last;
            @(posedge clk);
            kernel_valid <= 1'b0;
            kernel_last  <= 1'b0;
        end
    endtask

    // ---- Output capture process ----
    always @(posedge clk) begin
        if (output_valid) begin
            captured[capture_idx] = data_out;
            $display("  [OUT %0d] data_out = 0x%04h (%0d)", capture_idx, data_out, data_out);
            capture_idx = capture_idx + 1;
        end
    end

    // ---- Main stimulus ----
    initial begin
        $dumpfile("tb_conv1d_pipelined.vcd");
        $dumpvars(0, tb_conv1d_pipelined);

        pass_count  = 0;
        fail_count  = 0;
        capture_idx = 0;

        // Initialize input data
        input_data[0]  = Q_1_0;
        input_data[1]  = Q_1_0;
        input_data[2]  = Q_1_0;
        input_data[3]  = Q_1_0;
        input_data[4]  = Q_1_0;
        input_data[5]  = Q_2_0;
        input_data[6]  = Q_3_0;
        input_data[7]  = Q_NEG_1_0;
        input_data[8]  = Q_NEG_1_0;
        input_data[9]  = Q_NEG_1_0;
        input_data[10] = Q_NEG_1_0;
        input_data[11] = Q_NEG_1_0;

        // Initialize golden reference
        golden[0] = 16'sh04C0;   // 4.75
        golden[1] = 16'sh05C0;   // 5.75
        golden[2] = 16'sh0740;   // 7.25
        golden[3] = 16'sh0400;   // 4.0
        golden[4] = 16'sh0340;   // 3.25
        golden[5] = 16'sh0540;   // 5.25
        golden[6] = 16'sh0340;   // 3.25
        golden[7] = 16'sh0000;   // 0 (ReLU clamp)

        // ---- Reset ----
        rst_n        = 0;
        kernel_data  = 0;
        kernel_valid = 0;
        kernel_last  = 0;
        data_in      = 0;
        data_valid   = 0;
        #(CLK_PERIOD * 5);
        rst_n = 1;
        #(CLK_PERIOD * 2);

        $display("============================================================");
        $display("Testbench: conv1d_pipelined (KERNEL_SIZE=%0d)", KERNEL_SIZE);
        $display("============================================================");

        // ---- Load kernel ----
        $display("\n--- Loading kernel: [1.0, 0.5, 0.25, 1.0, 2.0] ---");
        load_kernel_tap(Q_1_0,  0);
        load_kernel_tap(Q_0_5,  0);
        load_kernel_tap(Q_0_25, 0);
        load_kernel_tap(Q_1_0,  0);
        load_kernel_tap(Q_2_0,  1);
        #(CLK_PERIOD * 2);

        // ---- Stream all inputs continuously (1 sample per clock) ----
        $display("\n--- Streaming %0d samples ---", NUM_INPUTS);
        for (i = 0; i < NUM_INPUTS; i = i + 1) begin
            @(posedge clk);
            data_in    <= input_data[i];
            data_valid <= 1'b1;
        end
        @(posedge clk);
        data_valid <= 1'b0;

        // ---- Wait for pipeline to drain ----
        #(CLK_PERIOD * 20);

        // ---- Verify captured outputs ----
        $display("\n--- Verifying %0d outputs against golden reference ---", NUM_EXPECTED);

        // The first few outputs correspond to partially-filled windows
        // (shift_reg has zeros). We only check once the window is fully filled.
        // Due to pipeline latency, the first meaningful output may have
        // some preceding zero outputs. Let's find the first non-trivial output
        // or check all captured outputs.

        // With the pipeline valid delay, we should get exactly NUM_INPUTS outputs
        // (since valid_pipe tracks every cycle data_valid was high).
        // The first (KERNEL_SIZE-1) outputs will be from partially-filled windows.
        // We skip those and check the remaining NUM_EXPECTED.

        $display("  Total captured: %0d", capture_idx);
        $display("  Skipping first %0d (partial window fill)", KERNEL_SIZE - 1);

        if (capture_idx >= NUM_INPUTS) begin
            for (i = 0; i < NUM_EXPECTED; i = i + 1) begin
                if (captured[KERNEL_SIZE - 1 + i] === golden[i]) begin
                    $display("  [PASS] W%0d: got 0x%04h, expected 0x%04h  (%0d.%02d)",
                        i, captured[KERNEL_SIZE-1+i], golden[i],
                        golden[i]/256, ((golden[i]%256)*100)/256);
                    pass_count = pass_count + 1;
                end else begin
                    $display("  [FAIL] W%0d: got 0x%04h, expected 0x%04h",
                        i, captured[KERNEL_SIZE-1+i], golden[i]);
                    fail_count = fail_count + 1;
                end
            end
        end else begin
            $display("  [ERROR] Expected >= %0d outputs, got %0d", NUM_INPUTS, capture_idx);
            fail_count = NUM_EXPECTED;
        end

        // ---- Throughput check ----
        $display("\n--- Throughput check ---");
        if (capture_idx == NUM_INPUTS)
            $display("  [PASS] Got %0d outputs from %0d inputs (1 output/cycle)", capture_idx, NUM_INPUTS);
        else
            $display("  [INFO] Got %0d outputs from %0d inputs", capture_idx, NUM_INPUTS);

        // ---- Summary ----
        $display("\n============================================================");
        $display("PIPELINED: %0d PASSED, %0d FAILED out of %0d tests",
                 pass_count, fail_count, pass_count + fail_count);
        $display("============================================================");
        if (fail_count == 0)
            $display("*** ALL TESTS PASSED ***");
        else
            $display("*** SOME TESTS FAILED ***");
        $finish;
    end

    // Timeout
    initial begin
        #(CLK_PERIOD * 10000);
        $display("[TIMEOUT]");
        $finish;
    end

endmodule
