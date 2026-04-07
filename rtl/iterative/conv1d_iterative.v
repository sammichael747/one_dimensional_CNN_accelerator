// ============================================================================
// Module: conv1d_iterative
// Description: Iterative 1D convolution accelerator with a single shared MAC.
//
// Key insight on MAC control: mac_clr and mac_en are driven combinationally
// from the current state so they take effect on the SAME clock edge as the
// state they correspond to. This avoids the classic off-by-one where a
// registered control signal arrives one cycle late.
//
// FSM flow: IDLE -> LOAD_KERNEL -> FILL -> COMPUTE (N cycles) -> OUTPUT -> COMPUTE ...
//   - First cycle of COMPUTE: clr + en (clear acc then accumulate tap 0)
//   - Remaining COMPUTE cycles: en only (accumulate taps 1..N-1)
//   - OUTPUT: latch ReLU(acc), wait for next sample, shift window
// ============================================================================

module conv1d_iterative #(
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
    output wire                    ready,

    // Output interface
    output wire signed [DATA_WIDTH-1:0] data_out,
    output reg                     output_valid
);

    // ========================================================================
    // State encoding
    // ========================================================================
    localparam [2:0] S_IDLE        = 3'd0,
                     S_LOAD_KERNEL = 3'd1,
                     S_FILL        = 3'd2,
                     S_COMPUTE     = 3'd3,
                     S_OUTPUT      = 3'd4;

    reg [2:0] state, next_state;

    // ========================================================================
    // Kernel register file
    // ========================================================================
    reg signed [DATA_WIDTH-1:0] kernel_regs [0:KERNEL_SIZE-1];
    reg [$clog2(KERNEL_SIZE):0] k_load_cnt;

    // ========================================================================
    // Input shift register (sliding window)
    // ========================================================================
    reg signed [DATA_WIDTH-1:0] shift_reg [0:KERNEL_SIZE-1];
    reg [$clog2(KERNEL_SIZE)+1:0] fill_count;

    // ========================================================================
    // Tap counter
    // ========================================================================
    reg [$clog2(KERNEL_SIZE):0] tap_idx;

    // ========================================================================
    // MAC — combinational control signals
    // ========================================================================
    // clr_acc: clear on first tap of each convolution window
    // en:      enable accumulation throughout COMPUTE state
    wire mac_clr = (state == S_COMPUTE) && (tap_idx == 0);
    wire mac_en  = (state == S_COMPUTE);

    wire signed [DATA_WIDTH-1:0] mac_a = shift_reg[tap_idx];
    wire signed [DATA_WIDTH-1:0] mac_b = kernel_regs[tap_idx];
    wire signed [DATA_WIDTH-1:0] mac_acc;

    mac_unit u_mac (
        .clk    (clk),
        .rst_n  (rst_n),
        .clr_acc(mac_clr),
        .en     (mac_en),
        .a      (mac_a),
        .b      (mac_b),
        .acc    (mac_acc)
    );

    // ========================================================================
    // ReLU
    // ========================================================================
    wire signed [DATA_WIDTH-1:0] relu_out;
    relu u_relu (
        .data_in (mac_acc),
        .data_out(relu_out)
    );

    reg signed [DATA_WIDTH-1:0] out_reg;
    assign data_out = out_reg;
    assign ready = (state == S_FILL) || (state == S_OUTPUT);

    // ========================================================================
    // FSM: next-state
    // ========================================================================
    always @(*) begin
        next_state = state;
        case (state)
            S_IDLE:
                if (kernel_valid)
                    next_state = S_LOAD_KERNEL;

            S_LOAD_KERNEL:
                if (kernel_last && kernel_valid)
                    next_state = S_FILL;

            S_FILL:
                if (data_valid && fill_count == KERNEL_SIZE - 1)
                    next_state = S_COMPUTE;

            S_COMPUTE:
                if (tap_idx == KERNEL_SIZE - 1)
                    next_state = S_OUTPUT;

            S_OUTPUT:
                if (data_valid)
                    next_state = S_COMPUTE;

            default: next_state = S_IDLE;
        endcase
    end

    // ========================================================================
    // FSM: state register
    // ========================================================================
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n)
            state <= S_IDLE;
        else
            state <= next_state;
    end

    // ========================================================================
    // Datapath control
    // ========================================================================
    integer i;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            k_load_cnt   <= 0;
            fill_count   <= 0;
            tap_idx      <= 0;
            output_valid <= 1'b0;
            out_reg      <= 16'sd0;
            for (i = 0; i < KERNEL_SIZE; i = i + 1) begin
                kernel_regs[i] <= 16'sd0;
                shift_reg[i]   <= 16'sd0;
            end
        end else begin
            output_valid <= 1'b0;

            case (state)
                S_IDLE: begin
                    if (kernel_valid) begin
                        kernel_regs[0] <= kernel_data;
                        k_load_cnt     <= 1;
                    end
                end

                S_LOAD_KERNEL: begin
                    if (kernel_valid) begin
                        kernel_regs[k_load_cnt] <= kernel_data;
                        k_load_cnt <= k_load_cnt + 1;
                    end
                end

                S_FILL: begin
                    if (data_valid) begin
                        for (i = KERNEL_SIZE-1; i > 0; i = i - 1)
                            shift_reg[i] <= shift_reg[i-1];
                        shift_reg[0] <= data_in;
                        fill_count   <= fill_count + 1;
                    end
                end

                S_COMPUTE: begin
                    if (tap_idx < KERNEL_SIZE - 1)
                        tap_idx <= tap_idx + 1;
                end

                S_OUTPUT: begin
                    // Pulse output_valid only on the cycle we enter this state
                    if (state != next_state || tap_idx != 0) begin
                        // First cycle: tap_idx was KERNEL_SIZE-1 coming from COMPUTE
                        // we set it to 0 below, so on subsequent cycles tap_idx==0
                    end

                    // Latch ReLU and assert valid on first cycle only
                    // (detect entry: previous state was COMPUTE, tap_idx still has old value)
                    if (tap_idx == KERNEL_SIZE - 1) begin
                        out_reg      <= relu_out;
                        output_valid <= 1'b1;
                        tap_idx      <= 0;
                    end

                    if (data_valid) begin
                        for (i = KERNEL_SIZE-1; i > 0; i = i - 1)
                            shift_reg[i] <= shift_reg[i-1];
                        shift_reg[0] <= data_in;
                    end
                end
            endcase
        end
    end

endmodule
