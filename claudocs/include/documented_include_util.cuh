// ============================================================================
// MEGAKERNEL UTILITIES - COMPREHENSIVE ANNOTATIONS
// ============================================================================
// This file contains the core infrastructure for the megakernel virtual machine:
// - instruction_state_t: Per-instruction storage for instructions, timings, page mappings
// - state<config>: Runtime state accessible to all workers during execution
// - dispatch_op: Template metaprogramming for routing opcodes to operation implementations
// - MAKE_WORKER: Macro that generates boilerplate for loader/storer/consumer/launcher workers
//
// KEY CONCEPTS:
// - Physical vs Logical Pages: Operations work with logical page IDs (lid), which are
//   mapped to physical page IDs (pid) by the page allocator. This enables page reuse.
// - Ring Buffers: Pipeline stages cycle through array slots using modulo arithmetic
// - Instruction Dispatch: At runtime, opcodes are matched to operation structs via templates
// ============================================================================

#pragma once

#include "kittens.cuh"
#include "config.cuh"

namespace megakernel {

// ============================================================================
// PAGE ID TERMINOLOGY
// ============================================================================
// pid -- physical page id: Index into the actual pages array in shared memory (0-12)
// lid -- logical page id: Abstract page identifier used by operations (0-N)
//
// Example: An operation might request "lid 0 = input, lid 1 = output"
//          The page allocator maps these to physical pages: lid 0 -> pid 5, lid 1 -> pid 8
//          This allows page reuse: once lid 0 is no longer needed, pid 5 can be reassigned

// ============================================================================
// INSTRUCTION STATE - Per-Pipeline-Stage Storage
// ============================================================================
// Each pipeline stage needs its own copy of instruction data, semaphores, and
// scratch space. This struct holds all per-instruction state.
//
// Alignment: 128 bytes ensures coalesced memory access and cache line alignment

template <typename config> struct __align__(128) instruction_state_t {
    // The instruction itself: opcode + operands (32 ints = 128 bytes)
    // Format depends on operation:
    //   instruction[0] = opcode (identifies which operation to execute)
    //   instruction[1...] = operation-specific parameters (addresses, dimensions, etc.)
    config::instruction_t instructions;

    // Timing data for profiling (128 ints = 512 bytes)
    // Each element records clock cycles for different events (load start, compute end, etc.)
    // Only populated if config::TIMING_RECORD_ENABLED is true
    config::timing_t timings;

    // Physical page mapping: pid_order[pid] = lid
    // - Maps physical page IDs to the logical IDs they currently hold
    // - Updated by page allocator each instruction based on dataflow
    // - Example: If lid 3 is stored in physical page 7, then pid_order[7] = 3
    int pid_order[config::NUM_PAGES];

    // Padding to round up to multiple of 32 for alignment
    // - Ensures next field starts at a good alignment boundary
    // - Helps with vectorized loads/stores
    int padding[((config::NUM_PAGES + 31) & ~31) - config::NUM_PAGES];

    // Semaphores for operation-specific synchronization
    // - Operations can request semaphores via init_semaphores()
    // - Example: attention might use semaphores to coordinate partial results across warps
    // - Each semaphore is 8 bytes (supports up to 32 semaphores)
    kittens::semaphore semaphores[config::DYNAMIC_SEMAPHORES];

    // Scratch space for temporary data (default 4096 bytes = 1024 ints)
    // - Used for intermediate results that don't fit in registers
    // - Examples: reduction buffers, permutation indices, small tensors
    // - Shared across all warps (requires synchronization if multiple warps use it)
    int scratch[config::SCRATCH_BYTES / 4];
};

// ============================================================================
// UTILITY FUNCTIONS
// ============================================================================

// Get the SM (Streaming Multiprocessor) ID this block is running on
// - Useful for distributing work across SMs
// - Returns 0 to (NUM_SMS - 1), where NUM_SMS is GPU-dependent (e.g., 132 on H100)
__device__ inline unsigned int get_smid() {
    unsigned int ret;
    asm volatile("mov.u32 %0, %smid;" : "=r"(ret));  // PTX instruction
    return ret;
}

// Get a unique worker ID for this thread block
// - Currently returns SM ID (useful for SM-aware scheduling)
// - Commented alternative: return blockIdx.x (block index in grid)
__device__ inline unsigned int get_worker_id() {
    return get_smid();
    // return blockIdx.x;
}

// ============================================================================
// OPERATION DISPATCH MECHANISM
// ============================================================================
// These templates implement a compile-time dispatch system that routes opcodes
// to the correct operation implementation. This is essentially a type-safe
// switch statement built with template metaprogramming.
//
// Example flow:
//   1. Instruction has opcode = 5
//   2. dispatch_op tries each op in ops... parameter pack
//   3. When it finds op with op::opcode == 5, calls op_dispatcher<op>::run(...)
//   4. This calls the appropriate worker function (loader::run, consumer::run, etc.)

// Base case: no operations matched the opcode
// - If we get here, the opcode is invalid (not implemented)
// - Executes "trap" instruction to halt with error
template <template <typename> typename op_dispatcher, typename... ops>
struct dispatch_op {
    template <typename return_t, typename config, typename globals,
              typename... args>
    __device__ static inline return_t run(int opcode, const globals &g,
                                          args &...a) {
        asm volatile("trap;\n");  // Trigger GPU trap (invalid opcode error)
        return return_t{};
    }
};

// Recursive case: try matching current op, otherwise try remaining ops
// - op: the current operation being checked
// - ops...: remaining operations to check if this one doesn't match
template <template <typename> typename op_dispatcher, typename op,
          typename... ops>
struct dispatch_op<op_dispatcher, op, ops...> {
    template <typename return_t, typename config, typename globals,
              typename... args>
    __device__ static inline return_t run(int opcode, const globals &g,
                                          args &...a) {
        // Check if current op's opcode matches
        if (opcode == op::opcode)
            // Match! Call the dispatcher for this op with provided arguments
            return op_dispatcher<op>::run(g, a...);
        else
            // No match, recursively try next operation in the pack
            return dispatch_op<op_dispatcher, ops...>::template run<
                return_t, config, globals, args...>(opcode, g, a...);
    }
};

// ============================================================================
// RING BUFFER UTILITIES
// ============================================================================
// Pipeline stages cycle through array slots. These helpers manage wraparound.

// Advance ring index forward by 'distance' positions (modulo N)
// - Example: ring_advance<4>(3, 1) = 0 (wrap around)
// - Default distance=1 for advancing by one step
template<int N>
__device__ static inline int ring_advance(int ring, int distance=1) {
    return (ring + distance) % N;
}

// Move ring index backward by 'distance' positions (modulo N)
// - Adding 16*N ensures result stays positive before modulo
// - Example: ring_retreat<4>(0, 1) = 3 (wrap backwards)
template<int N>
__device__ static inline int ring_retreat(int ring, int distance=1) {
    return (ring + 16*N - distance) % N;
}

// ============================================================================
// PAGE STRUCTURES
// ============================================================================
// Pages are fixed-size chunks of shared memory used to stage data

// Full page: 16KB by default
// - Used for main data storage (input/output tiles, intermediate results)
// - ptr() method returns void* pointer at optional byte offset
template <typename config> struct page {
    int data[config::PAGE_SIZE / sizeof(int)];  // Store as int array for alignment

    // Get pointer to page data at byte offset (mutable version)
    __device__ inline void *ptr(int byte_offset = 0) {
        return (void *)(data + byte_offset / sizeof(int));
    }

    // Get pointer to page data at byte offset (const version)
    __device__ inline const void *ptr(int byte_offset = 0) const {
        return (const void *)(data + byte_offset / sizeof(int));
    }
};

// Mini page: Smaller pages for special purposes
// - Used when config defines MINI_PAGE_SIZE (not in default config)
// - Could be used for metadata, small control structures, etc.
template <typename config> struct mini_page {
    int data[config::MINI_PAGE_SIZE / sizeof(int)];
};

// ============================================================================
// MEGAKERNEL STATE - Runtime State Accessible to All Workers
// ============================================================================
// This struct contains all runtime state that workers need to execute instructions.
// It's passed by reference to all worker main_loop functions.

template <typename config> struct state {
    // ========================================================================
    // INSTRUCTION PIPELINE STATE
    // ========================================================================

    // Array type for all instruction states (one per pipeline stage)
    using instruction_state_array_t =
        instruction_state_t<config>[config::INSTRUCTION_PIPELINE_STAGES];

    // Reference to the actual instruction state array (stored in shared memory)
    instruction_state_array_t &all_instructions;

    // Semaphore arrays for instruction lifecycle synchronization
    using instruction_semaphore_array_t =
        kittens::semaphore[config::INSTRUCTION_PIPELINE_STAGES];

    // instruction_arrived: Controller signals when instruction is ready to execute
    // instruction_finished: Workers signal when they're done with instruction
    instruction_semaphore_array_t &instruction_arrived, &instruction_finished;

    // Current instruction being executed
    // - instruction_index: Absolute instruction number (0, 1, 2, ...)
    // - instruction_ring: Which pipeline slot is being used (0 or 1 for 2-stage pipeline)
    int instruction_index, instruction_ring;

    // Cached copy of page order in registers (for faster access than shared memory)
    int reg_pid_order[config::NUM_PAGES];

    // ========================================================================
    // INSTRUCTION ACCESSOR METHODS
    // ========================================================================
    // These helpers access the current instruction's data based on instruction_ring

    // Get current instruction array (mutable)
    __device__ inline int (&instruction())[config::INSTRUCTION_WIDTH] {
        return all_instructions[instruction_ring].instructions;
    }

    // Get current instruction array (const)
    __device__ inline const int (&instruction()
                                     const)[config::INSTRUCTION_WIDTH] {
        return all_instructions[instruction_ring].instructions;
    }

    // Get current timing array (mutable)
    __device__ inline int (&timing())[config::TIMING_WIDTH] {
        return all_instructions[instruction_ring].timings;
    }

    // Get current timing array (const)
    __device__ inline const int (&timing() const)[config::TIMING_WIDTH] {
        return all_instructions[instruction_ring].timings;
    }

    // Get current page order mapping (mutable)
    __device__ inline int (&pid_order())[config::NUM_PAGES] {
        return all_instructions[instruction_ring].pid_order;
    }

    // Get current page order mapping (const)
    __device__ inline const int (&pid_order() const)[config::NUM_PAGES] {
        return all_instructions[instruction_ring].pid_order;
    }

    // Get pointer to scratch space for current instruction
    __device__ inline void *scratch() const {
        return (void *)&all_instructions[instruction_ring].scratch[0];
    }

    // Zero out scratch space (useful for accumulation buffers)
    // Template parameter: number of bytes to zero (must be multiple of 4)
    template <int num_bytes> __device__ inline void zero_scratch() {
        static_assert(num_bytes % 4 == 0, "num_bytes must be a multiple of 4");
        constexpr auto num_floats = num_bytes / 4;
        // Interpret scratch as float vector and zero it using kittens warp primitives
        auto &scratch_vec = *reinterpret_cast<kittens::sv_fl<num_floats> *>(scratch());
        kittens::warp::zero(scratch_vec);
        kittens::warp::sync();
    }

    // Get current instruction's semaphore array (mutable)
    __device__ inline kittens::semaphore (
        &semaphores())[config::DYNAMIC_SEMAPHORES] {
        return all_instructions[instruction_ring].semaphores;
    }

    // Get current instruction's semaphore array (const)
    __device__ inline const kittens::semaphore (
        &semaphores() const)[config::DYNAMIC_SEMAPHORES] {
        return all_instructions[instruction_ring].semaphores;
    }

    // ========================================================================
    // INSTRUCTION LIFECYCLE CONTROL
    // ========================================================================

    // Wait for controller to signal that current instruction is ready
    // - Waits on instruction_arrived semaphore with alternating phase bit
    // - Phase bit prevents false wakeups from previous pipeline iterations
    // - Also caches the shared memory address of pid_order for fast access
    __device__ inline void await_instruction() {
        kittens::wait(instruction_arrived[instruction_ring],
             (instruction_index / config::INSTRUCTION_PIPELINE_STAGES) & 1);
        // Cache shared memory address of pid_order for fast lds access
        pid_order_shared_addr =
            static_cast<uint32_t>(__cvta_generic_to_shared(&(pid_order()[0])));
    }

    // Signal that this worker is done with current instruction and advance to next
    // - arrive() on instruction_finished semaphore
    // - Advance instruction_index and instruction_ring
    __device__ inline void next_instruction() {
        __syncwarp();  // Ensure all threads in warp are ready
        if (kittens::laneid() == 0) {  // Only lane 0 signals (avoid duplicates)
#ifdef MK_DEBUG
            printf("Thread %d: arriving at instruction finished %d\n",
                   threadIdx.x, instruction_ring);
#endif
            kittens::arrive(instruction_finished[instruction_ring]);
        }
        instruction_index++;
        instruction_ring =
            ring_advance<config::INSTRUCTION_PIPELINE_STAGES>(instruction_ring);
    }

    // ========================================================================
    // PAGE MANAGEMENT
    // ========================================================================

    // Array type for all pages in shared memory
    using page_array_t = page<config>[config::NUM_PAGES];

    // Reference to actual pages array in shared memory
    page_array_t &pages;

    // Semaphores for page lifecycle synchronization
    // - page_finished[pid][bit]: Signals when page pid is done for this instruction
    // - Multiple bits allow multi-stage synchronization (for complex dependencies)
    using page_semaphore_array_t =
        kittens::semaphore[config::NUM_PAGES]
                          [config::INSTRUCTION_PIPELINE_STAGES_BITS];
    page_semaphore_array_t &page_finished;

    // Convert logical page ID (lid) to physical page ID (pid)
    // - Uses lds instruction to load from shared memory at cached address
    // - Faster than directly accessing pid_order()[lid]
    __device__ inline int pid(int lid) {
        int ret;
        kittens::move<int>::lds(ret, pid_order_shared_addr + lid * sizeof(int));
        return ret;
    }

    // Wait until physical page is ready to be read/written
    // - Waits on all semaphore bits for this page
    // - Phase bits derived from instruction_index prevent false wakeups
    __device__ inline void wait_page_ready(int pid) {
#pragma unroll
        for (int i = 0; i < config::INSTRUCTION_PIPELINE_STAGES_BITS; i++) {
            auto bit = (instruction_index >> i) & 1;
            kittens::wait(page_finished[pid][i], bit);
        }
    }

    // Signal that we're done with physical page (with reference count)
    // - count: How many threads/warps are releasing this page
    // - All semaphore bits get the arrival signal
    __device__ inline void finish_page(int pid, int count) {
#pragma unroll
        for (int i = 0; i < config::INSTRUCTION_PIPELINE_STAGES_BITS; i++) {
            arrive(page_finished[pid][i], count);
        }
    }

    // Warp-collective version: only lane 0 signals
    __device__ inline void warp_finish_page(int pid, int count) {
        if (kittens::warp::laneid() == 0) {
            finish_page(pid, count);
        }
    }

    // ========================================================================
    // BLACKWELL-SPECIFIC: Tensor Memory Management
    // ========================================================================
#ifdef KITTENS_BLACKWELL
    // Semaphore for tensor memory operations (Blackwell architecture)
    kittens::semaphore &tensor_finished;

    // Wait for tensor memory to be ready for reuse
    __device__ inline void wait_tensor_ready() {
        kittens::wait(tensor_finished, instruction_index % 2);
    }
#endif

    // ========================================================================
    // SEMAPHORE READINESS
    // ========================================================================

    // Semaphore signaling that dynamic semaphores are initialized and ready
    // - Controller sets this up before workers can use operation semaphores
    kittens::semaphore &semaphores_ready;

    __device__ inline void wait_semaphores_ready() {
        kittens::wait(semaphores_ready, instruction_index % 2);
    }

    // ========================================================================
    // TIMING AND PROFILING
    // ========================================================================

    // Clock cycle count when kernel started (for computing deltas)
    uint64_t start_clock;

    // Record a timing event
    // - event_id: Index into timing array (see TEVENT_* constants below)
    // - Stores (current_clock - start_clock) at timing()[event_id]
    __device__ inline void record(int event_id) {
        if constexpr (config::TIMING_RECORD_ENABLED) {
            uint64_t current = clock64();
            int diff = (int)(current - start_clock);
            timing()[event_id] = diff;
        }
    }

    // ========================================================================
    // BLACKWELL-SPECIFIC: Tensor Allocator
    // ========================================================================
#ifdef KITTENS_BLACKWELL
    // Number of CTAs (thread blocks) for tensor allocation
    // - 2 if using clusters, 1 otherwise
    static constexpr int NCTA_TENSOR_ALLOC = config::CLUSTER_BLOCKS > 1 ? 2 : 1;

    // Tensor allocator manages distributed tensor memory
    using tensor_allocator_t =
        ::kittens::tensor_allocator<1, NCTA_TENSOR_ALLOC>;
    tensor_allocator_t &tensor_alloc;
#endif

    // ========================================================================
    // CACHED ADDRESSES
    // ========================================================================

    // Shared memory address of pid_order (cached for fast lds access)
    uint32_t pid_order_shared_addr;

    // ========================================================================
    // DEBUG UTILITY
    // ========================================================================

    __device__ inline void print() {
        printf("Kittens Virtual Machine State being printed by thread %d, "
               "block %d\n  Instruction index: %d, Instruction ring: %d\n",
               threadIdx.x, blockIdx.x, instruction_index, instruction_ring);
    }
};

// ============================================================================
// TIMING EVENT CONSTANTS
// ============================================================================
// These constants define indices into the timing array for different events.
// Used with mks.record(event_id) to track when different stages complete.

// Controller events
constexpr int TEVENT_CONTROLLER_START = 0;
constexpr int TEVENT_IFETCH_DONE = 1;        // Instruction fetch complete
constexpr int TEVENT_PAGE_ALLOC_DONE = 2;    // Page allocation complete
constexpr int TEVENT_SEMS_SETUP = 3;         // Semaphores initialized
constexpr int TEVENT_CONTROLLER_END = 4;

// Worker start events
constexpr int TEVENT_LOADER_START = 5;
constexpr int TEVENT_LAUNCHER_START = 7;
constexpr int TEVENT_STORER_START = 9;

// Consumer events (need NUM_CONSUMER_WARPS * 2 slots)
// - Each consumer warp records start and end
constexpr int TEVENT_CONSUMER_START = 11;

// Global memory operation events
constexpr int TEVENT_AT_GMEM_WAIT = 44;      // Started waiting on global memory
constexpr int TEVENT_DONE_GMEM_WAIT = 45;    // Finished waiting
constexpr int TEVENT_AT_GMEM_STORE = 46;     // Started global memory store
constexpr int TEVENT_DONE_GMEM_STORE = 47;   // Finished store

// Operation lifecycle events
constexpr int TEVENT_FIRST_LOAD = 48;        // First data loaded
constexpr int TEVENT_FIRST_USE = 49;         // First compute started
constexpr int TEVENT_FIRST_STORE = 50;       // First result stored

constexpr int TEVENT_LAST_LOAD = 51;         // Last data loaded
constexpr int TEVENT_LAST_USE = 52;          // Last compute finished
constexpr int TEVENT_LAST_STORE = 53;        // Last result stored

constexpr int TEVENT_OUTPUT_READY = 54;      // Final output ready

// Free slots for custom events
constexpr int FREE_SLOTS_START = 55;

// Reserved slots for specific operation profiling
constexpr int TEVENT_TRIPLES_START = 100;
constexpr int TEVENT_TRIPLES_END = 110;
constexpr int TEVENT_TRIPLES_STORE_START = 124;
constexpr int TEVENT_TRIPLES_OUTPUT_READY = 125;

} // namespace megakernel

// ============================================================================
// DEBUG MACROS
// ============================================================================
// These macros insert debug prints when MK_DEBUG is defined

#ifdef MK_DEBUG
#define MK_DEBUG_PRINT_START(msg)                                              \
    printf("Thread %d: starting main loop for %s\n", threadIdx.x, msg);
#define MK_DEBUG_PRINT_END(msg)                                                \
    printf("Thread %d: exiting main loop for %s\n", threadIdx.x, msg);
#else
#define MK_DEBUG_PRINT_START(msg)
#define MK_DEBUG_PRINT_END(msg)
#endif

// ============================================================================
// MAKE_WORKER MACRO - Worker Code Generation
// ============================================================================
// This macro generates the boilerplate code for each worker type (loader,
// storer, consumer, launcher). It creates a namespace with:
// - op_dispatcher struct: Wraps operation's worker-specific run() method
// - main_loop function: Loops over instructions, dispatching to operations
//
// Parameters:
//   name: Worker name (loader, storer, consumer, launcher)
//   start_event: Timing event ID for this worker's start
//   is_consumer: true for consumer warps, false for others (affects timing)
//
// Generated code structure:
//   namespace megakernel::name {
//       template<...> struct name_op_dispatcher { ... }
//       template<...> void main_loop(...) { ... }
//   }
//
// Usage example:
//   MAKE_WORKER(loader, TEVENT_LOADER_START, false)
//   // Creates megakernel::loader::main_loop<config, globals, ops...>()

#define MAKE_WORKER(name, start_event, is_consumer)                            \
    namespace megakernel {                                                     \
    namespace name {                                                           \
                                                                               \
    /* Dispatcher struct: routes to operation's worker-specific method */     \
    template <typename config, typename globals> struct name##_op_dispatcher { \
        template <typename op> struct dispatcher {                             \
            __device__ static inline void                                      \
            run(const globals &g, ::megakernel::state<config> &mks) {          \
                /* Call the operation's worker method (e.g., op::loader::run) */ \
                op::name::run(g, mks);                                         \
            }                                                                  \
        };                                                                     \
    };                                                                         \
                                                                               \
    /* Main loop: fetch instructions and dispatch to operations */            \
    template <typename config, typename globals, typename... ops>              \
    __device__ void main_loop(const globals &g,                                \
                              ::megakernel::state<config> &mks) {              \
        MK_DEBUG_PRINT_START(#name);                                           \
        /* Number of instructions to execute (from globals.instructions) */   \
        int num_iters = g.instructions.rows();                                 \
        /* Loop over all instructions */                                       \
        for (mks.instruction_index = 0, mks.instruction_ring = 0;              \
             mks.instruction_index < num_iters; mks.next_instruction()) {      \
            /* Wait for controller to prepare instruction */                   \
            mks.await_instruction();                                           \
            /* Record timing event (only lane 0 to avoid duplicates) */        \
            if (kittens::laneid() == 0) {                                               \
                if (is_consumer) {                                             \
                    /* Consumers: each warp gets its own timing slot */        \
                    mks.record(start_event + 2 * kittens::warpid());                    \
                } else {                                                       \
                    /* Non-consumers: single timing slot per worker type */    \
                    mks.record(start_event);                                   \
                }                                                              \
            }                                                                  \
            /* Dispatch to operation based on opcode in instruction[0] */      \
            dispatch_op<name##_op_dispatcher<config, globals>::dispatcher,     \
                        ops...>::template run<void, config, globals,           \
                                              ::megakernel::state<config>>(    \
                mks.instruction()[0], g, mks);                                 \
            /* Record completion timing */                                     \
            if (kittens::laneid() == 0) {                                               \
                if (is_consumer) {                                             \
                    mks.record(start_event + 2 * kittens::warpid() + 1);                \
                } else {                                                       \
                    mks.record(start_event + 1);                               \
                }                                                              \
            }                                                                  \
        }                                                                      \
        __syncwarp();  /* Ensure all threads finish before exiting */          \
        MK_DEBUG_PRINT_END(#name);                                             \
    }                                                                          \
    }                                                                          \
    }
