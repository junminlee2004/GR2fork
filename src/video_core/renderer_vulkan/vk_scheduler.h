// SPDX-FileCopyrightText: Copyright 2025 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <array>
#include <atomic>
#include <bit>
#include <condition_variable>
#include <cstring>
#include <memory>
#include <mutex>
#include <thread>
#include <queue>

#include "common/assert.h"
#include "common/interval_set.h"
#include "common/unique_function.h"
#include "video_core/amdgpu/regs_color.h"
#include "video_core/amdgpu/regs_primitive.h"
#include "video_core/renderer_vulkan/vk_command_chunk.h"
#include "video_core/renderer_vulkan/vk_command_recorder.h"
#include "video_core/renderer_vulkan/vk_resource_pool.h"
#include "video_core/renderer_vulkan/vk_semaphore.h"
#include "vulkan/vulkan.hpp"

namespace tracy {
class VkCtxScope;
}

namespace Vulkan {

class Instance;
class RecordThread;
class Scheduler;
struct SubmitRequest;

struct RenderAttachment {
    vk::ImageView image_view;
    vk::ImageLayout image_layout;
    std::array<u32, 4> clear_value;
    union {
        u32 is_clear;
        struct {
            bool has_depth;
            bool depth_clear;
            bool has_stencil;
            bool stencil_clear;
        };
    };
};
static_assert(std::has_unique_object_representations_v<RenderAttachment>);
static_assert(sizeof(RenderAttachment) == 32);

struct RenderState {
    std::array<RenderAttachment, 8> color_attachments;
    RenderAttachment depth_stencil_attachment;
    u16 width;
    u16 height;
    u16 num_layers;
    u16 num_color_attachments;

    // Four explicit word compares: the OR-of-XORs form keeps the compare
    // inline, where an equality chain or a memcmp folds back into a bcmp call.
    static bool AttachmentEqual(const RenderAttachment& a, const RenderAttachment& b) noexcept {
        const auto wa = std::bit_cast<std::array<u64, 4>>(a);
        const auto wb = std::bit_cast<std::array<u64, 4>>(b);
        return ((wa[0] ^ wb[0]) | (wa[1] ^ wb[1]) | (wa[2] ^ wb[2]) | (wa[3] ^ wb[3])) == 0;
    }

    // Invariants: every producer zeroes the colour slots at and past
    // num_color_attachments and no consumer reads them, so the tail needs no
    // compare; num_color_attachments <= 8 because it is std::bit_width of the
    // pipeline key's u32 mrt_mask, which is what bounds the loop safely.
    bool operator==(const RenderState& other) const noexcept {
        if (width != other.width || height != other.height || num_layers != other.num_layers ||
            num_color_attachments != other.num_color_attachments) {
            return false;
        }
        if (!AttachmentEqual(depth_stencil_attachment, other.depth_stencil_attachment)) {
            return false;
        }
        for (u32 i = 0; i < num_color_attachments; ++i) {
            if (!AttachmentEqual(color_attachments[i], other.color_attachments[i])) {
                return false;
            }
        }
        return true;
    }
};
static_assert(std::has_unique_object_representations_v<RenderState>);

struct SubmitInfo {
    std::array<vk::Semaphore, 4> wait_semas;
    std::array<u64, 4> wait_ticks;
    std::array<vk::Semaphore, 4> signal_semas;
    std::array<u64, 4> signal_ticks;
    vk::Fence fence;
    u32 num_wait_semas;
    u32 num_signal_semas;

    void AddWait(vk::Semaphore semaphore, u64 tick = 1) {
        wait_semas[num_wait_semas] = semaphore;
        wait_ticks[num_wait_semas++] = tick;
    }

    void AddSignal(vk::Semaphore semaphore, u64 tick = 1) {
        signal_semas[num_signal_semas] = semaphore;
        signal_ticks[num_signal_semas++] = tick;
    }

    void AddSignal(vk::Fence fence) {
        this->fence = fence;
    }
};

using Viewports = boost::container::static_vector<vk::Viewport, AmdGpu::NUM_VIEWPORTS>;
using Scissors = boost::container::static_vector<vk::Rect2D, AmdGpu::NUM_VIEWPORTS>;
using ColorWriteMasks = std::array<vk::ColorComponentFlags, AmdGpu::NUM_COLOR_BUFFERS>;
struct StencilOps {
    vk::StencilOp fail_op{};
    vk::StencilOp pass_op{};
    vk::StencilOp depth_fail_op{};
    vk::CompareOp compare_op{};

    bool operator==(const StencilOps& other) const {
        return fail_op == other.fail_op && pass_op == other.pass_op &&
               depth_fail_op == other.depth_fail_op && compare_op == other.compare_op;
    }
};

// Games can leave float dynamic-state registers non-finite; NaN != NaN makes a
// value compare re-arm the dirty bit and re-emit the command on every draw.
// Every T compared here is float-only and padding-free, so every byte is a
// value byte.
template <typename T>
bool SameFloatBits(const T& a, const T& b) {
    using Bits = std::array<u32, sizeof(T) / sizeof(u32)>;
    return std::bit_cast<Bits>(a) == std::bit_cast<Bits>(b);
}

struct DynamicState {
    struct {
        bool viewports : 1;
        bool scissors : 1;

        bool depth_test_enabled : 1;
        bool depth_write_enabled : 1;
        bool depth_compare_op : 1;

        bool depth_bounds_test_enabled : 1;
        bool depth_bounds : 1;

        bool depth_bias_enabled : 1;
        bool depth_bias : 1;

        bool stencil_test_enabled : 1;
        bool stencil_front_ops : 1;
        bool stencil_front_reference : 1;
        bool stencil_front_write_mask : 1;
        bool stencil_front_compare_mask : 1;
        bool stencil_back_ops : 1;
        bool stencil_back_reference : 1;
        bool stencil_back_write_mask : 1;
        bool stencil_back_compare_mask : 1;

        bool primitive_restart_enable : 1;
        bool rasterizer_discard_enable : 1;
        bool cull_mode : 1;
        bool front_face : 1;

        bool blend_constants : 1;
        bool color_write_masks : 1;
        bool line_width : 1;
        bool feedback_loop_enabled : 1;
    } dirty_state{};

    Viewports viewports{};
    Scissors scissors{};

    bool depth_test_enabled{};
    bool depth_write_enabled{};
    vk::CompareOp depth_compare_op{};

    bool depth_bounds_test_enabled{};
    float depth_bounds_min{};
    float depth_bounds_max{};

    bool depth_bias_enabled{};
    float depth_bias_constant{};
    float depth_bias_clamp{};
    float depth_bias_slope{};

    bool stencil_test_enabled{};
    StencilOps stencil_front_ops{};
    u32 stencil_front_reference{};
    u32 stencil_front_write_mask{};
    u32 stencil_front_compare_mask{};
    StencilOps stencil_back_ops{};
    u32 stencil_back_reference{};
    u32 stencil_back_write_mask{};
    u32 stencil_back_compare_mask{};

    bool primitive_restart_enable{};
    bool rasterizer_discard_enable{};
    vk::CullModeFlags cull_mode{};
    vk::FrontFace front_face{};

    std::array<float, 4> blend_constants{};
    ColorWriteMasks color_write_masks{};
    float line_width{};
    bool feedback_loop_enabled{};

    // Every re-arm of the dirty bits bumps this; a consumer that skipped a
    // Commit must run once past it. GPU-command-thread confined like
    // dirty_state.
    u64 invalidate_gen{1};

    /// Counts mask changes no pipeline declares dynamic; drained per 300 frames.
    u64 color_write_mask_skips_{};

    /// Commits the dynamic state to the scheduler's current command buffer.
    void Commit(const Instance& instance, Scheduler& scheduler);

    /// Emits the dirty state through cmdbuf's dynamic state setters.
    template <typename CmdBuf>
    void CommitTo(const Instance& instance, CmdBuf& cmdbuf);

    /// Invalidates all dynamic state to be flushed into the next command buffer.
    void Invalidate() {
        std::memset(&dirty_state, 0xFF, sizeof(dirty_state));
        ++invalidate_gen;
    }

    // Raw view of the dirty bitfield for skip-cache verification. Unused bits
    // are stable between two reads of the same object, so they cannot forge a
    // mismatch either way.
    u32 DirtyBits() const {
        u32 bits{};
        static_assert(sizeof(dirty_state) <= sizeof(bits));
        std::memcpy(&bits, &dirty_state, sizeof(dirty_state));
        return bits;
    }

    u64 DrainColorWriteMaskSkips() {
        return std::exchange(color_write_mask_skips_, u64{0});
    }

    void SetViewports(const Viewports& viewports_) {
        if (!std::ranges::equal(viewports, viewports_, SameFloatBits<vk::Viewport>)) {
            viewports = viewports_;
            dirty_state.viewports = true;
        }
    }

    void SetScissors(const Scissors& scissors_) {
        if (!std::ranges::equal(scissors, scissors_)) {
            scissors = scissors_;
            dirty_state.scissors = true;
        }
    }

    void SetDepthTestEnabled(const bool enabled) {
        if (depth_test_enabled != enabled) {
            depth_test_enabled = enabled;
            dirty_state.depth_test_enabled = true;
        }
    }

    void SetDepthWriteEnabled(const bool enabled) {
        if (depth_write_enabled != enabled) {
            depth_write_enabled = enabled;
            dirty_state.depth_write_enabled = true;
        }
    }

    void SetDepthCompareOp(const vk::CompareOp compare_op) {
        if (depth_compare_op != compare_op) {
            depth_compare_op = compare_op;
            dirty_state.depth_compare_op = true;
        }
    }

    void SetDepthBoundsTestEnabled(const bool enabled) {
        if (depth_bounds_test_enabled != enabled) {
            depth_bounds_test_enabled = enabled;
            dirty_state.depth_bounds_test_enabled = true;
        }
    }

    void SetDepthBounds(const float min, const float max) {
        if (!SameFloatBits(depth_bounds_min, min) || !SameFloatBits(depth_bounds_max, max)) {
            depth_bounds_min = min;
            depth_bounds_max = max;
            dirty_state.depth_bounds = true;
        }
    }

    void SetDepthBiasEnabled(const bool enabled) {
        if (depth_bias_enabled != enabled) {
            depth_bias_enabled = enabled;
            dirty_state.depth_bias_enabled = true;
        }
    }

    void SetDepthBias(const float constant, const float clamp, const float slope) {
        if (!SameFloatBits(depth_bias_constant, constant) ||
            !SameFloatBits(depth_bias_clamp, clamp) || !SameFloatBits(depth_bias_slope, slope)) {
            depth_bias_constant = constant;
            depth_bias_clamp = clamp;
            depth_bias_slope = slope;
            dirty_state.depth_bias = true;
        }
    }

    void SetStencilTestEnabled(const bool enabled) {
        if (stencil_test_enabled != enabled) {
            stencil_test_enabled = enabled;
            dirty_state.stencil_test_enabled = true;
        }
    }

    void SetStencilOps(const StencilOps& front_ops, const StencilOps& back_ops) {
        if (stencil_front_ops != front_ops) {
            stencil_front_ops = front_ops;
            dirty_state.stencil_front_ops = true;
        }
        if (stencil_back_ops != back_ops) {
            stencil_back_ops = back_ops;
            dirty_state.stencil_back_ops = true;
        }
    }

    void SetStencilReferences(const u32 front_reference, const u32 back_reference) {
        if (stencil_front_reference != front_reference) {
            stencil_front_reference = front_reference;
            dirty_state.stencil_front_reference = true;
        }
        if (stencil_back_reference != back_reference) {
            stencil_back_reference = back_reference;
            dirty_state.stencil_back_reference = true;
        }
    }

    void SetStencilWriteMasks(const u32 front_write_mask, const u32 back_write_mask) {
        if (stencil_front_write_mask != front_write_mask) {
            stencil_front_write_mask = front_write_mask;
            dirty_state.stencil_front_write_mask = true;
        }
        if (stencil_back_write_mask != back_write_mask) {
            stencil_back_write_mask = back_write_mask;
            dirty_state.stencil_back_write_mask = true;
        }
    }

    void SetStencilCompareMasks(const u32 front_compare_mask, const u32 back_compare_mask) {
        if (stencil_front_compare_mask != front_compare_mask) {
            stencil_front_compare_mask = front_compare_mask;
            dirty_state.stencil_front_compare_mask = true;
        }
        if (stencil_back_compare_mask != back_compare_mask) {
            stencil_back_compare_mask = back_compare_mask;
            dirty_state.stencil_back_compare_mask = true;
        }
    }

    void SetPrimitiveRestartEnabled(const bool enabled) {
        if (primitive_restart_enable != enabled) {
            primitive_restart_enable = enabled;
            dirty_state.primitive_restart_enable = true;
        }
    }

    void SetCullMode(const vk::CullModeFlags cull_mode_) {
        if (cull_mode != cull_mode_) {
            cull_mode = cull_mode_;
            dirty_state.cull_mode = true;
        }
    }

    void SetFrontFace(const vk::FrontFace front_face_) {
        if (front_face != front_face_) {
            front_face = front_face_;
            dirty_state.front_face = true;
        }
    }

    void SetBlendConstants(const std::array<float, 4> blend_constants_) {
        if (!SameFloatBits(blend_constants, blend_constants_)) {
            blend_constants = blend_constants_;
            dirty_state.blend_constants = true;
        }
    }

    void SetRasterizerDiscardEnabled(const bool enabled) {
        if (rasterizer_discard_enable != enabled) {
            rasterizer_discard_enable = enabled;
            dirty_state.rasterizer_discard_enable = true;
        }
    }

    void SetColorWriteMasks(const ColorWriteMasks& color_write_masks_) {
        if (!std::ranges::equal(color_write_masks, color_write_masks_)) {
            color_write_masks = color_write_masks_;
            dirty_state.color_write_masks = true;
        }
    }

    void SetLineWidth(const float width) {
        if (!SameFloatBits(line_width, width)) {
            line_width = width;
            dirty_state.line_width = true;
        }
    }

    void SetAttachmentFeedbackLoopEnabled(const bool enabled) {
        if (feedback_loop_enabled != enabled) {
            feedback_loop_enabled = enabled;
            dirty_state.feedback_loop_enabled = true;
        }
    }
};

using SessionFunc = Common::UniqueFunction<void>;
using SubmitFunc = Common::UniqueFunction<void, SubmitInfo&>;

class Scheduler {
public:
    explicit Scheduler(const Instance& instance, bool threaded_recording = false);
    ~Scheduler();

    /// Sends the current execution context to the GPU
    /// and increments the scheduler timeline semaphore.
    void Flush(SubmitInfo& info);

    /// Sends the current execution context to the GPU
    /// and increments the scheduler timeline semaphore.
    void Flush();

    /// Sends the current execution context to the GPU and waits for it to complete.
    void Finish();

    /// Where a blocking wait came from, so the cost can be attributed; one
    /// counter pair per site, summed on the waiting thread. A RecordDrain stall
    /// inside a Finish, FaultBuffer or DownloadImage wait counts under both sites.
    enum class WaitSite : u8 {
        Finish,
        FaultBuffer,
        DownloadImage,
        RecordDrain,
        Count,
    };
    struct WaitStat {
        u64 count{};
        u64 ns{};
    };
    std::array<WaitStat, static_cast<size_t>(WaitSite::Count)>& WaitStats() {
        return wait_stats_;
    }
    struct RenderScopeStats {
        u64 calls;       // BeginRendering entries
        u64 restarts;    // of those, the ones that really opened a pass
        u64 interrupted; // entries that found no pass open: a dispatch or barrier closed it
    };
    /// GPU command thread: returns and resets the render scope census.
    RenderScopeStats DrainRenderScopeStats() {
        const RenderScopeStats out{rs_calls_, rs_restarts_, rs_interrupted_};
        rs_calls_ = rs_restarts_ = rs_interrupted_ = 0;
        return out;
    }
    /// GPU command thread: whether a dynamic rendering pass is open right now.
    [[nodiscard]] bool IsRendering() const noexcept {
        return is_rendering;
    }

    void RecordWait(WaitSite site, u64 ns) {
        auto& w = wait_stats_[static_cast<size_t>(site)];
        ++w.count;
        w.ns += ns;
    }

    /// Waits for the given tick, attributing any blocking to a call site.
    /// Returns the recorded wait duration in RDTSC ticks (converted by callers
    /// via EstimateRDTSCFrequency), zero when the tick was already free.
    u64 WaitTagged(u64 tick, WaitSite site);

    /// Waits for the given tick to trigger on the GPU.
    void Wait(u64 tick);

    /// Blocks until the record thread has issued the submit that signals the given tick.
    void WaitSubmitted(u64 tick);

    /// Resets the current command buffer; follows a Finish at shutdown.
    void ResetCommandBuffer();

    /// Attempts to execute operations whose tick the GPU has caught up with.
    void PopPendingOperations();

    /// Executes every operation whose tick the GPU has caught up with, without throttling.
    void DrainPendingOperations();

    /// Starts a new rendering scope with provided state.
    void BeginRendering(const RenderState& new_state);

    /// Ends current rendering scope.
    void EndRendering();

    /// Starts a new session.
    void BeginSession();

    /// Returns the current command buffer used for uploads.
    vk::CommandBuffer UploadCommandBuffer();

    /// Sets a function to be called on every session finalization.
    void SetSessionCallback(SessionFunc&& on_session) {
        this->on_session = std::move(on_session);
    }

    /// Sets a function to be called on every scheduler submission.
    void SetSubmitCallback(SubmitFunc&& on_submit) {
        this->on_submit = std::move(on_submit);
    }

    /// Returns the current render state.
    const RenderState& GetRenderState() const {
        return render_state;
    }

    /// Returns the current pipeline dynamic state tracking.
    DynamicState& GetDynamicState() {
        return dynamic_state;
    }

    /// Returns a recorder for the current command buffer.
    [[nodiscard]] CommandRecorder CommandBuffer() noexcept {
        return CommandRecorder{*this};
    }

    /// Returns the current command buffer.
    [[nodiscard]] vk::CommandBuffer RawCommandBuffer() const {
        ASSERT_MSG(!threaded_recording, "The recording thread owns the command buffer");
        return sessions.back().primary;
    }

    /// Whether the command buffer is recorded on a dedicated thread.
    [[nodiscard]] bool HasRecordingThread() const noexcept {
        return threaded_recording;
    }

    /// Runs func(cmdbuf) on the current command buffer: at once, or on the record thread in
    /// recording order. func holds values only, never pointers into caller memory.
    template <typename F>
    void Record(F&& func) {
        if (!threaded_recording) {
            func(sessions.back().primary);
            return;
        }
        if (!chunk->Fits<F>(0)) {
            DispatchChunk();
        }
        chunk->Record(std::forward<F>(func));
    }

    /// Threaded recording only: like Record, with size payload bytes the caller fills before the
    /// next record; func runs as func(cmdbuf, payload).
    template <typename F>
    [[nodiscard]] std::byte* RecordWithPayload(size_t size, F&& func) {
        ASSERT_MSG(threaded_recording, "RecordWithPayload needs the recording thread");
        if (!chunk->Fits<F>(size)) {
            DispatchChunk();
        }
        return chunk->RecordWithPayload(size, std::forward<F>(func));
    }

    /// Returns the current command buffer tick.
    [[nodiscard]] u64 CurrentTick() const noexcept {
        return work_semaphore.CurrentTick();
    }

    /// Returns true when a tick has been triggered by the GPU.
    [[nodiscard]] bool IsFree(u64 tick) noexcept {
        if (work_semaphore.IsFree(tick)) {
            return true;
        }
        work_semaphore.Refresh();
        return work_semaphore.IsFree(tick);
    }

    /// Returns the scheduler timeline semaphore.
    [[nodiscard]] Semaphore* GetWorkSemaphore() noexcept {
        return &work_semaphore;
    }

    /// Defers an operation until the gpu has reached the current cpu tick.
    /// Will be run when submitting or calling PopPendingOperations.
    void DeferOperation(Common::UniqueFunction<void>&& func) {
        std::unique_lock lk(pending_ops_mutex);
        pending_ops.emplace(std::move(func), CurrentTick());
        pending_ops_count.fetch_add(1, std::memory_order_release);
    }

    /// Defers an operation until the gpu has reached the current cpu tick.
    /// Runs as soon as possible in another thread.
    void DeferPriorityOperation(Common::UniqueFunction<void>&& func) {
        DeferPriorityOperationAt(CurrentTick(), std::move(func));
    }

    /// Defers an operation until the gpu has reached the given tick. The tick
    /// must belong to an already submitted batch: the waiter thread never
    /// flushes, so an unsubmitted tick would never signal.
    void DeferPriorityOperationAt(u64 gpu_tick, Common::UniqueFunction<void>&& func) {
        {
            std::unique_lock lk(priority_pending_ops_mutex);
            priority_pending_ops.emplace(std::move(func), gpu_tick);
        }
        priority_pending_ops_cv.notify_one();
    }

    static std::mutex submit_mutex;

private:
    void EndSession();

    void SubmitExecution(SubmitInfo& info);

    /// Hands the current chunk, and the submit to issue after it, to the record thread.
    void DispatchChunk(const SubmitRequest* request = nullptr);

    void PriorityPendingOpsThread(std::stop_token stoken);

    const Instance& instance;
    Semaphore work_semaphore;
    CommandPool command_pool;
    DynamicState dynamic_state;
    SessionFunc on_session{};
    SubmitFunc on_submit{};
    struct Session {
        vk::CommandBuffer upload{};
        vk::CommandBuffer primary{};
    };
    // The recorder's inline path reads sessions directly.
    friend class CommandRecorder;
    std::vector<Session> sessions;
    std::condition_variable_any event_cv;
    struct PendingOp {
        Common::UniqueFunction<void> callback;
        u64 gpu_tick;
    };
    std::queue<PendingOp> pending_ops;
    std::atomic<u64> pending_ops_count{};
    // Non-empty-queue poll throttle (pending_pop_throttle setting, latched at
    // construction). GPU-command-thread confined like the polls it counts.
    u32 pop_poll_throttle_{};
    u32 pop_poll_counter_{};
    std::recursive_mutex pending_ops_mutex;
    std::queue<PendingOp> priority_pending_ops;
    std::mutex priority_pending_ops_mutex;
    std::condition_variable_any priority_pending_ops_cv;
    std::jthread priority_pending_ops_thread;
    RenderState render_state;
    bool is_rendering = false;
    std::array<WaitStat, static_cast<size_t>(WaitSite::Count)> wait_stats_{};
    u64 rs_calls_{};
    u64 rs_restarts_{};
    u64 rs_interrupted_{};
    tracy::VkCtxScope* profiler_scope{};
    const bool threaded_recording;
    std::unique_ptr<RecordThread> record_thread;
    std::unique_ptr<CommandChunk> chunk;
};

} // namespace Vulkan
