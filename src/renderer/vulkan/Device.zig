//! The Vulkan device context.
//!
//! This is shared by the renderers of all surfaces. It has one queue and one
//! timeline semaphore that counts the submissions to it.
//!
//! Every submission is completed by one thread, in the order they were
//! submitted, whatever happens to it: a submission that fails or that the
//! device is lost with still completes, exactly once, and in its turn. The
//! generic renderer relies on this, because it reuses its frame states in
//! the order that it draws them. The thread sleeps while there's nothing to
//! complete.
const Device = @This();

const std = @import("std");
const builtin = @import("builtin");
const Allocator = std.mem.Allocator;
const vk = @import("vulkan");
const global = @import("../../global.zig");
const Dmabuf = @import("../Dmabuf.zig");
const MemoryPool = @import("MemoryPool.zig");
const Pipeline = @import("Pipeline.zig");
const Sampler = @import("Sampler.zig");
const shaders = @import("shaders.zig");

const log = std.log.scoped(.vulkan);

/// Device extensions that we can't render without.
const required_extensions = [_][*:0]const u8{
    vk.device_extensions.khr_push_descriptor.name,
};

/// Device extensions that we need to export images as DMA-BUFs. Without any
/// one of them we present through CPU memory.
const dmabuf_extensions = [_][*:0]const u8{
    vk.device_extensions.khr_external_memory_fd.name,
    vk.device_extensions.ext_external_memory_dma_buf.name,
    vk.device_extensions.ext_image_drm_format_modifier.name,
    vk.device_extensions.ext_queue_family_foreign.name,
};

const validation_layer = "VK_LAYER_KHRONOS_validation";

/// We always render to R8G8B8A8, which DRM names in the opposite order.
pub const drm_format: u32 = @bitCast(@as([4]u8, "AB24".*));

/// The formats that a target can be drawn to with. Both store the same
/// pixels, but an sRGB format makes the GPU blend in linear space. Every
/// image we draw to can be viewed as either.
pub const target_formats = [_]vk.Format{ .r8g8b8a8_unorm, .r8g8b8a8_srgb };

/// The Vulkan loader. All other functions are loaded through this one.
extern fn vkGetInstanceProcAddr(
    instance: ?vk.Instance,
    name: [*:0]const u8,
) callconv(vk.vulkan_call_conv) vk.PfnVoidFunction;

/// Options used when creating the Vulkan device.
pub const Options = struct {
    /// Whatever will import the images we export. If this is null, they are
    /// not exported.
    consumer: ?Consumer = null,

    pub const Consumer = struct {
        context: *anyopaque,

        /// Returns whether the consumer can import images with this DRM
        /// format and modifier. This is only called by `init`.
        supports: *const fn (context: *anyopaque, fourcc: u32, modifier: u64) bool,
    };
};

/// A memory layout for exported images that the consumer can import too.
pub const Modifier = struct {
    modifier: u64,
    planes: u32,
    max_extent: vk.Extent3D,

    pub const linear = 0;
};

/// GPU work, embedded in whatever has to know when it completes. It must stay
/// in place until `callback` is called.
pub const Submission = struct {
    /// Called on the completion thread, which serves all surfaces, so this
    /// must not block on anything but the GPU. The device doesn't use the
    /// submission after this is called.
    callback: *const fn (self: *Submission, result: Result) void,

    /// The timeline value that is signaled when the work is done, or null if
    /// it couldn't be submitted.
    value: ?u64 = null,
    node: std.DoublyLinkedList.Node = .{},

    pub const Result = enum {
        /// The GPU finished the work.
        complete,
        /// The work was never submitted.
        failed,
        /// The device was lost. The GPU doesn't use anything of the work
        /// anymore, but may not have finished it.
        lost,
    };
};

alloc: Allocator,
vki: vk.InstanceProxy,
vkd: vk.DeviceProxy,
messenger: vk.DebugUtilsMessengerEXT = .null,

/// Used by tests to check which exported images a second device can import.
physical_device: vk.PhysicalDevice,
queue: vk.Queue,
queue_family: u32,
memory: vk.PhysicalDeviceMemoryProperties,

/// The maximum width and height of the images we draw to.
max_image_size: u32,

/// The modifiers that images can be exported with. If this is empty, frames
/// can't be exported.
modifiers: []const Modifier,

/// Memory for the textures and buffers of all surfaces.
memory_pool: MemoryPool,

/// Shared by surfaces that run out of images due to implicit fences.
fences: @import("ImagePool.zig").Fences = .{},

/// What the built-in shaders sample images with.
sampler: Sampler = undefined,

/// The layout of all pipelines, with a single push descriptor set.
set_layout: vk.DescriptorSetLayout = .null,
pipeline_layout: vk.PipelineLayout = .null,

/// The built-in pipelines for each of `target_formats`, which all surfaces
/// share. They're created when a surface first needs them.
pipelines: [target_formats.len]?shaders.PipelineCollection = @splat(null),
alpha_pipeline: ?Pipeline = null,
pipelines_mutex: std.Io.Mutex = .init,

/// Protects the queue and all fields below.
mutex: std.Io.Mutex = .init,
timeline: vk.Semaphore,
last_value: u64 = 0,

/// Submissions that haven't been completed, oldest first.
pending: std.DoublyLinkedList = .{},
pending_cond: std.Io.Condition = .init,
stopping: bool = false,

/// Set for good when the device is lost. Nothing is submitted after that.
/// This is atomic so that it can be read without the mutex.
lost: std.atomic.Value(bool) = .init(false),

completion_thread: std.Thread,

pub fn init(alloc: Allocator, options: Options) !*Device {
    const vki, const messenger = try initInstance(alloc);
    errdefer deinitInstance(alloc, vki, messenger);

    const candidate = try chooseDevice(alloc, vki, options);
    errdefer alloc.free(candidate.modifiers);

    const props = vki.getPhysicalDeviceProperties(candidate.pdev);
    log.info("device={s} dmabuf modifiers={d}", .{
        std.mem.sliceTo(&props.device_name, 0),
        candidate.modifiers.len,
    });
    if (candidate.modifiers.len == 0) log.warn(
        "device can't share images with the compositor, presenting through CPU memory",
        .{},
    );

    const vkd = try initDevice(alloc, vki, &candidate);
    errdefer deinitDevice(alloc, vkd);

    const timeline = try vkd.createSemaphore(&.{
        .p_next = &vk.SemaphoreTypeCreateInfo{
            .semaphore_type = .timeline,
            .initial_value = 0,
        },
    }, null);
    errdefer vkd.destroySemaphore(timeline, null);

    const self = try alloc.create(Device);
    errdefer alloc.destroy(self);
    self.* = .{
        .alloc = alloc,
        .vki = vki,
        .vkd = vkd,
        .messenger = messenger,
        .physical_device = candidate.pdev,
        .queue = vkd.getDeviceQueue(candidate.queue_family, 0),
        .queue_family = candidate.queue_family,
        .memory = vki.getPhysicalDeviceMemoryProperties(candidate.pdev),
        .max_image_size = props.limits.max_image_dimension_2d,
        .modifiers = candidate.modifiers,
        .memory_pool = .{ .device = self },
        .timeline = timeline,
        .completion_thread = undefined,
    };

    self.sampler = try .init(.{
        .device = self,
        .min_filter = .linear,
        .mag_filter = .linear,
        .address_mode_u = .clamp_to_edge,
        .address_mode_v = .clamp_to_edge,
    });
    errdefer self.sampler.deinit();

    self.set_layout, self.pipeline_layout = try Pipeline.initLayout(vkd);
    errdefer {
        vkd.destroyPipelineLayout(self.pipeline_layout, null);
        vkd.destroyDescriptorSetLayout(self.set_layout, null);
    }

    try self.startCompletionThread();
    return self;
}

/// All renderers that use this device must be gone, but the images that they
/// exported may still be in use.
pub fn deinit(self: *Device, alloc: Allocator) void {
    self.stopCompletionThread();
    self.fences.deinit(alloc);

    // There is nothing left to wait for, but validation doesn't know that
    // the queue is done with the semaphore until we say so.
    self.vkd.deviceWaitIdle() catch {};

    self.deinitPipelines();
    self.vkd.destroyPipelineLayout(self.pipeline_layout, null);
    self.vkd.destroyDescriptorSetLayout(self.set_layout, null);
    self.sampler.deinit();
    self.memory_pool.deinit();
    self.vkd.destroySemaphore(self.timeline, null);
    deinitDevice(alloc, self.vkd);
    deinitInstance(alloc, self.vki, self.messenger);

    alloc.free(self.modifiers);
    alloc.destroy(self);
}

//---------------------------------------------------------------
// Submission

/// Submit a command buffer, or complete `submission` as failed when its turn
/// comes if there is none. Can be called from any thread.
///
/// This doesn't return an error because the caller must not handle one before
/// earlier submissions complete. The callback is called in any case. Returns
/// whether there is anything to wait for.
pub fn submit(self: *Device, submission: *Submission, cmd: ?vk.CommandBuffer) bool {
    const io = global.io();
    self.mutex.lockUncancelable(io);
    defer self.mutex.unlock(io);

    const value = if (cmd) |v| self.submitLocked(v) else null;
    submission.value = value;
    self.pending.append(&submission.node);
    self.pending_cond.signal(io);
    return value != null;
}

/// Returns the timeline value of the submission, or null if the GPU won't
/// execute any of it.
fn submitLocked(self: *Device, cmd: vk.CommandBuffer) ?u64 {
    if (self.isLost()) return null;

    const value = self.last_value + 1;
    self.vkd.queueSubmit2(self.queue, &.{.{
        .command_buffer_info_count = 1,
        .p_command_buffer_infos = &.{.{
            .command_buffer = cmd,
            .device_mask = 0,
        }},
        .signal_semaphore_info_count = 1,
        .p_signal_semaphore_infos = &.{.{
            .semaphore = self.timeline,
            .value = value,
            .stage_mask = .{ .all_commands = true },
            .device_index = 0,
        }},
    }}, .null) catch |err| switch (err) {
        // The work may have been submitted, so this counts as a success for
        // everything that it uses.
        error.DeviceLost => self.setLost(),

        else => {
            log.warn("failed to submit a frame err={}", .{err});
            return null;
        },
    };

    self.last_value = value;
    return value;
}

pub fn isLost(self: *const Device) bool {
    return self.lost.load(.acquire);
}

/// The mutex must be held, so that nothing is submitted after this.
fn setLost(self: *Device) void {
    if (self.lost.swap(true, .acq_rel)) return;
    log.warn("the device was lost, terminals can't be drawn until Ghostty is restarted", .{});
}

/// The fake driver builds a device without going through init or deinit.
pub const Test = if (builtin.is_test) struct {
    pub const start = startCompletionThread;
    pub const stop = stopCompletionThread;
} else void;

fn startCompletionThread(self: *Device) !void {
    self.completion_thread = try std.Thread.spawn(.{}, completionMain, .{self});
    self.completion_thread.setName(global.io(), "vulkan") catch {};
}

/// Completes everything that was submitted and stops the thread.
fn stopCompletionThread(self: *Device) void {
    {
        const io = global.io();
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        self.stopping = true;
        self.pending_cond.signal(io);
    }
    self.completion_thread.join();
}

fn completionMain(self: *Device) void {
    while (self.nextPending()) |submission| {
        submission.callback(submission, self.wait(submission.value));
    }
}

/// Remove the oldest pending submission, waiting until there is one. Returns
/// null if there won't be any more.
fn nextPending(self: *Device) ?*Submission {
    const io = global.io();
    self.mutex.lockUncancelable(io);
    defer self.mutex.unlock(io);
    while (true) {
        if (self.pending.popFirst()) |node| return @fieldParentPtr("node", node);
        if (self.stopping) return null;
        self.pending_cond.waitUncancelable(io, &self.mutex);
    }
}

/// Wait until the GPU doesn't use anything of a submission anymore. This also
/// has to wait if the device is lost. Vulkan guarantees that the wait returns
/// then, and that nothing is in use after that, whatever it returns.
fn wait(self: *Device, value_: ?u64) Submission.Result {
    const value = value_ orelse return .failed;

    const io = global.io();
    var logged = false;
    while (true) {
        if (self.vkd.waitSemaphores(&.{
            .semaphore_count = 1,
            .p_semaphores = &.{self.timeline},
            .p_values = &.{value},
        }, std.math.maxInt(u64))) |result| {
            // What was drawn is undefined if the device is lost.
            if (result == .success) return if (self.isLost()) .lost else .complete;
        } else |err| switch (err) {
            error.DeviceLost => {
                self.mutex.lockUncancelable(io);
                defer self.mutex.unlock(io);
                self.setLost();
                return .lost;
            },

            // We ran out of memory, which says nothing about the GPU. It may
            // still be using everything that this submission refers to, so
            // all we can do is ask again.
            else => {
                if (!logged) log.warn("failed to wait for a frame, retrying err={}", .{err});
                logged = true;
                io.sleep(.fromMilliseconds(10), .awake) catch {};
            },
        }
    }
}

//---------------------------------------------------------------
// Resources

/// Allocate memory for a single resource, see `chooseMemoryType`. Most
/// resources should use `memory_pool` instead.
///
/// This locks the pool. See `allocateLocked` for why.
pub fn allocate(
    self: *Device,
    requirements: vk.MemoryRequirements,
    required: vk.MemoryPropertyFlags,
    preferred: vk.MemoryPropertyFlags,
    p_next: ?*const anyopaque,
) !vk.DeviceMemory {
    const io = global.io();
    self.memory_pool.mutex.lockUncancelable(io);
    defer self.memory_pool.mutex.unlock(io);
    return try self.allocateLocked(requirements, required, preferred, p_next);
}

/// Like `allocate`, but the caller has locked `memory_pool.mutex`.
///
/// All memory that we allocate comes from here. The pool keeps some that
/// nothing uses, and that must never be why there isn't enough. So if there
/// isn't, the pool gives all of it back, and only then can this fail. The lock
/// keeps the pool from getting any more like that until we're done.
pub fn allocateLocked(
    self: *Device,
    requirements: vk.MemoryRequirements,
    required: vk.MemoryPropertyFlags,
    preferred: vk.MemoryPropertyFlags,
    p_next: ?*const anyopaque,
) !vk.DeviceMemory {
    const info: vk.MemoryAllocateInfo = .{
        .p_next = p_next,
        .allocation_size = requirements.size,
        .memory_type_index = try self.chooseMemoryType(
            requirements.memory_type_bits,
            required,
            preferred,
        ),
    };
    return self.vkd.allocateMemory(&info, null) catch |err| switch (err) {
        // The blocks for buffers are mapped, so they take host memory too.
        error.OutOfDeviceMemory, error.OutOfHostMemory => {
            if (!self.memory_pool.releaseUnused()) return err;
            return try self.vkd.allocateMemory(&info, null);
        },
        else => return err,
    };
}

/// Returns a type of memory that has all `required` properties, and the
/// `preferred` properties too if there is one.
pub fn chooseMemoryType(
    self: *const Device,
    bits: u32,
    required: vk.MemoryPropertyFlags,
    preferred: vk.MemoryPropertyFlags,
) error{NoMemoryType}!u32 {
    return self.memoryType(bits, required.merge(preferred)) orelse
        self.memoryType(bits, required) orelse
        error.NoMemoryType;
}

fn memoryType(self: *const Device, bits: u32, properties: vk.MemoryPropertyFlags) ?u32 {
    // Using these needs a device feature, and they're slow.
    const excluded: vk.MemoryPropertyFlags = .{
        .device_coherent_amd = true,
        .device_uncached_amd = true,
    };

    for (self.memory.memory_types[0..self.memory.memory_type_count], 0..) |memory_type, i| {
        if (bits & (@as(u32, 1) << @intCast(i)) == 0) continue;
        const flags = memory_type.property_flags;
        if (flags.intersect(excluded).toInt() != 0) continue;
        if (flags.contains(properties)) return @intCast(i);
    }

    return null;
}

/// The built-in pipelines for targets of the given format. The device owns
/// them.
pub fn builtinPipelines(self: *Device, format: vk.Format) !shaders.PipelineCollection {
    const i = std.mem.indexOfScalar(vk.Format, &target_formats, format).?;

    const io = global.io();
    self.pipelines_mutex.lockUncancelable(io);
    defer self.pipelines_mutex.unlock(io);
    if (self.pipelines[i] == null) {
        self.pipelines[i] = try shaders.initPipelines(self, format);
    }
    return self.pipelines[i].?;
}

/// The export pass always writes to the UNORM view, regardless of the
/// surface's blending mode. Opaque surfaces never need this pipeline.
pub fn alphaPipeline(self: *Device) !Pipeline {
    const io = global.io();
    self.pipelines_mutex.lockUncancelable(io);
    defer self.pipelines_mutex.unlock(io);
    if (self.alpha_pipeline == null) {
        self.alpha_pipeline = try shaders.initAlphaPipeline(self);
    }
    return self.alpha_pipeline.?;
}

pub fn deinitPipelines(self: *Device) void {
    if (self.alpha_pipeline) |pipeline| pipeline.deinit(self.vkd);
    for (&self.pipelines) |*pipelines| {
        if (pipelines.*) |*v| shaders.deinitPipelines(self, v);
    }
}

//---------------------------------------------------------------
// Instance

fn initInstance(alloc: Allocator) !struct { vk.InstanceProxy, vk.DebugUtilsMessengerEXT } {
    const vkb: vk.BaseWrapper = .load(vkGetInstanceProcAddr);

    // Asking an older loader for a newer version is an error.
    if (try loaderVersion(vkb) < vk.API_VERSION_1_3.toU32()) {
        log.warn("the Vulkan loader is too old, Ghostty requires Vulkan 1.3", .{});
        return error.VulkanOutdated;
    }

    const validation: Validation = if (builtin.mode == .debug)
        try .init(alloc, vkb)
    else
        .none;
    const validate = validation != .none;
    const layers: []const [*:0]const u8 = if (validate) &.{validation_layer} else &.{};
    const extensions: []const [*:0]const u8 = switch (validation) {
        .none => &.{},
        .basic => &.{vk.instance_extensions.ext_debug_utils.name},
        .sync => &.{
            vk.instance_extensions.ext_debug_utils.name,
            vk.instance_extensions.ext_layer_settings.name,
        },
    };

    // Also find missing barriers, which isn't on by default.
    const validate_sync: vk.LayerSettingsCreateInfoEXT = .{
        .setting_count = 1,
        .p_settings = &.{.{
            .p_layer_name = validation_layer,
            .p_setting_name = "validate_sync",
            .type = .bool32_ext,
            .value_count = 1,
            .p_values = &vk.Bool32.true,
        }},
    };

    const handle = try vkb.createInstance(&.{
        .p_next = if (validation == .sync) &validate_sync else null,
        .p_application_info = &.{
            .p_application_name = "Ghostty",
            .application_version = 0,
            .p_engine_name = "Ghostty",
            .engine_version = 0,
            .api_version = vk.API_VERSION_1_3.toU32(),
        },
        .enabled_layer_count = @intCast(layers.len),
        .pp_enabled_layer_names = layers.ptr,
        .enabled_extension_count = @intCast(extensions.len),
        .pp_enabled_extension_names = extensions.ptr,
    }, null);

    const wrapper = alloc.create(vk.InstanceWrapper) catch |err| {
        const destroy: vk.PfnDestroyInstance = @ptrCast(vkGetInstanceProcAddr(handle, "vkDestroyInstance").?);
        destroy(handle, null);
        return err;
    };
    wrapper.* = .load(handle, vkGetInstanceProcAddr);
    const vki: vk.InstanceProxy = .init(handle, wrapper);
    errdefer deinitInstance(alloc, vki, .null);

    if (!validate) return .{ vki, .null };
    return .{ vki, try vki.createDebugUtilsMessengerEXT(&.{
        .message_severity = .{
            .info_ext = true,
            .warning_ext = true,
            .error_ext = true,
        },
        .message_type = .{
            .general_ext = true,
            .validation_ext = true,
            .performance_ext = true,
        },
        .pfn_user_callback = &debugCallback,
    }, null) };
}

fn deinitInstance(
    alloc: Allocator,
    vki: vk.InstanceProxy,
    messenger: vk.DebugUtilsMessengerEXT,
) void {
    if (messenger != .null) vki.destroyDebugUtilsMessengerEXT(messenger, null);
    vki.destroyInstance(null);
    alloc.destroy(vki.wrapper);
}

fn loaderVersion(vkb: vk.BaseWrapper) !u32 {
    // A Vulkan 1.0 loader doesn't have this function.
    if (vkb.dispatch.vkEnumerateInstanceVersion == null) return vk.API_VERSION_1_0.toU32();
    return try vkb.enumerateInstanceVersion();
}

/// What the installed validation layer can do for us.
const Validation = enum {
    none,
    basic,
    /// It also has a setting for synchronization validation.
    sync,

    fn init(alloc: Allocator, vkb: vk.BaseWrapper) !Validation {
        const layers = try vkb.enumerateInstanceLayerPropertiesAlloc(alloc);
        defer alloc.free(layers);
        for (layers) |*layer| {
            if (std.mem.eql(
                u8,
                std.mem.sliceTo(&layer.layer_name, 0),
                validation_layer,
            )) break;
        } else {
            log.info("Vulkan validation layers aren't installed", .{});
            return .none;
        }

        const extensions = try vkb.enumerateInstanceExtensionPropertiesAlloc(
            validation_layer,
            alloc,
        );
        defer alloc.free(extensions);
        if (!hasExtensions(extensions, &.{vk.instance_extensions.ext_debug_utils.name})) {
            log.info("Vulkan validation layers are too old", .{});
            return .none;
        }

        if (!hasExtensions(extensions, &.{vk.instance_extensions.ext_layer_settings.name})) {
            log.info("Vulkan validation layers are too old to validate synchronization", .{});
            return .basic;
        }

        return .sync;
    }
};

/// The number of errors that validation found in this process. Tests fail if
/// there are any.
pub var validation_errors: std.atomic.Value(usize) = .init(0);

fn debugCallback(
    severity: vk.DebugUtilsMessageSeverityFlagsEXT,
    _: vk.DebugUtilsMessageTypeFlagsEXT,
    data_: ?*const vk.DebugUtilsMessengerCallbackDataEXT,
    _: ?*anyopaque,
) callconv(vk.vulkan_call_conv) vk.Bool32 {
    const data = data_ orelse return .false;
    const message = std.mem.span(data.p_message orelse return .false);
    if (severity.error_ext) {
        _ = validation_errors.fetchAdd(1, .monotonic);
        log.err("{s}", .{message});
    } else if (severity.warning_ext)
        log.warn("{s}", .{message})
    else
        log.debug("{s}", .{message});
    return .false;
}

//---------------------------------------------------------------
// Device selection

/// A physical device that can render for us.
const Candidate = struct {
    pdev: vk.PhysicalDevice,
    queue_family: u32,
    rank: Rank,
    modifiers: []const Modifier,
};

/// How much we want to use a device, most important first.
const Rank = struct {
    sharing: Sharing,
    hardware: bool,

    /// What the modifiers that a device has in common with the consumer say
    /// about it. We want to be on the GPU that the consumer composites with.
    /// Only that one is likely to support the same tiled layouts, whereas
    /// consumers support linear images from any GPU or even from the CPU.
    const Sharing = enum {
        none,
        linear,
        tiled,

        fn init(modifiers: []const Modifier) Sharing {
            for (modifiers) |m| if (m.modifier != Modifier.linear) return .tiled;
            return if (modifiers.len > 0) .linear else .none;
        }
    };

    fn betterThan(self: Rank, other: Rank) bool {
        if (self.sharing != other.sharing) {
            return @backingInt(self.sharing) > @backingInt(other.sharing);
        }
        return self.hardware and !other.hardware;
    }
};

/// Choose the best device. If several are equally good this is the first one,
/// because the order is how the user's system expresses a preference.
fn chooseDevice(alloc: Allocator, vki: vk.InstanceProxy, options: Options) !Candidate {
    const pdevs = try vki.enumeratePhysicalDevicesAlloc(alloc);
    defer alloc.free(pdevs);

    var best: ?Candidate = null;
    errdefer if (best) |v| alloc.free(v.modifiers);
    for (pdevs) |pdev| {
        const candidate = try inspectDevice(alloc, vki, pdev, options) orelse continue;
        if (best) |v| {
            if (!candidate.rank.betterThan(v.rank)) {
                alloc.free(candidate.modifiers);
                continue;
            }
            alloc.free(v.modifiers);
        }
        best = candidate;
    }

    return best orelse {
        log.warn("no device supports Vulkan 1.3 and what else Ghostty requires", .{});
        return error.NoDevice;
    };
}

/// Returns null if we can't render with the device.
fn inspectDevice(
    alloc: Allocator,
    vki: vk.InstanceProxy,
    pdev: vk.PhysicalDevice,
    options: Options,
) !?Candidate {
    const props = vki.getPhysicalDeviceProperties(pdev);
    const name = std.mem.sliceTo(&props.device_name, 0);
    if (props.api_version < vk.API_VERSION_1_3.toU32()) {
        log.info("skipping device={s}, it doesn't support Vulkan 1.3", .{name});
        return null;
    }

    var features_13: vk.PhysicalDeviceVulkan13Features = .{};
    var features_12: vk.PhysicalDeviceVulkan12Features = .{ .p_next = &features_13 };
    var features: vk.PhysicalDeviceFeatures2 = .{ .p_next = &features_12, .features = .{} };
    vki.getPhysicalDeviceFeatures2(pdev, &features);
    if (features_12.timeline_semaphore != .true or
        features_13.synchronization_2 != .true or
        features_13.dynamic_rendering != .true)
    {
        log.info("skipping device={s}, it lacks a required feature", .{name});
        return null;
    }

    const extensions = try vki.enumerateDeviceExtensionPropertiesAlloc(pdev, null, alloc);
    defer alloc.free(extensions);
    if (!hasExtensions(extensions, &required_extensions)) {
        log.info("skipping device={s}, it lacks a required extension", .{name});
        return null;
    }

    const families = try vki.getPhysicalDeviceQueueFamilyPropertiesAlloc(pdev, alloc);
    defer alloc.free(families);
    const queue_family: u32 = for (families, 0..) |family, i| {
        if (family.queue_flags.graphics) break @intCast(i);
    } else {
        log.info("skipping device={s}, it has no graphics queue", .{name});
        return null;
    };

    const modifiers: []const Modifier = modifiers: {
        const consumer = options.consumer orelse break :modifiers &.{};
        if (!hasExtensions(extensions, &dmabuf_extensions)) break :modifiers &.{};
        break :modifiers try sharedModifiers(alloc, vki, pdev, consumer);
    };
    errdefer comptime unreachable;

    const rank: Rank = .{
        .sharing = .init(modifiers),
        .hardware = props.device_type != .cpu,
    };
    log.debug("found device={s} type={t} sharing={t}", .{ name, props.device_type, rank.sharing });
    return .{
        .pdev = pdev,
        .queue_family = queue_family,
        .rank = rank,
        .modifiers = modifiers,
    };
}

fn hasExtensions(
    available: []const vk.ExtensionProperties,
    wanted: []const [*:0]const u8,
) bool {
    return for (wanted) |name| {
        for (available) |*ext| {
            if (std.mem.eql(u8, std.mem.sliceTo(&ext.extension_name, 0), std.mem.span(name))) break;
        } else break false;
    } else true;
}

/// The modifiers that we can export with and that the consumer can import.
/// That the consumer claims support doesn't mean that it can import our
/// images, so presentation must still be able to fall back to CPU memory.
fn sharedModifiers(
    alloc: Allocator,
    vki: vk.InstanceProxy,
    pdev: vk.PhysicalDevice,
    consumer: Options.Consumer,
) ![]const Modifier {
    var formats: [target_formats.len][]const vk.DrmFormatModifierPropertiesEXT = undefined;
    var formats_len: usize = 0;
    defer for (formats[0..formats_len]) |list| alloc.free(list);
    for (target_formats, &formats) |format, *list| {
        list.* = try formatModifiers(alloc, vki, pdev, format);
        formats_len += 1;
    }

    var result: std.ArrayList(Modifier) = .empty;
    errdefer result.deinit(alloc);
    for (formats[0]) |props| {
        const modifier = props.drm_format_modifier;
        if (props.drm_format_modifier_plane_count > Dmabuf.max_planes) continue;

        // Every image has a view for each format that we draw with.
        const drawable = for (formats) |list| {
            const features = for (list) |v| {
                if (v.drm_format_modifier == modifier) break v.drm_format_modifier_tiling_features;
            } else break false;
            if (!features.contains(.{
                .color_attachment = true,
                .color_attachment_blend = true,
            })) break false;
        } else true;
        if (!drawable) continue;
        if (!consumer.supports(consumer.context, drm_format, modifier)) continue;
        const max_extent = exportableExtent(vki, pdev, modifier) orelse continue;
        try result.append(alloc, .{
            .modifier = modifier,
            .planes = props.drm_format_modifier_plane_count,
            .max_extent = max_extent,
        });
    }

    return try result.toOwnedSlice(alloc);
}

/// The modifiers that a device supports for a format, and what for. The caller
/// owns the list.
pub fn formatModifiers(
    alloc: Allocator,
    vki: vk.InstanceProxy,
    pdev: vk.PhysicalDevice,
    format: vk.Format,
) Allocator.Error![]const vk.DrmFormatModifierPropertiesEXT {
    // The first call gets the count, and the second the list itself.
    var list: vk.DrmFormatModifierPropertiesListEXT = .{};
    var format_props: vk.FormatProperties2 = .{
        .p_next = &list,
        .format_properties = undefined,
    };
    vki.getPhysicalDeviceFormatProperties2(pdev, format, &format_props);
    const result = try alloc.alloc(
        vk.DrmFormatModifierPropertiesEXT,
        list.drm_format_modifier_count,
    );
    list.p_drm_format_modifier_properties = result.ptr;
    vki.getPhysicalDeviceFormatProperties2(pdev, format, &format_props);
    return result;
}

/// The size of the largest image that we can export with the modifier, or null
/// if we can't export any.
fn exportableExtent(
    vki: vk.InstanceProxy,
    pdev: vk.PhysicalDevice,
    modifier: u64,
) ?vk.Extent3D {
    var external: vk.ExternalImageFormatProperties = .{
        .external_memory_properties = .{
            .external_memory_features = .{},
            .compatible_handle_types = .{},
        },
    };
    var props: vk.ImageFormatProperties2 = .{
        .p_next = &external,
        .image_format_properties = undefined,
    };

    // This must match how `ImagePool` creates images.
    const formats: vk.ImageFormatListCreateInfo = .{
        .view_format_count = target_formats.len,
        .p_view_formats = &target_formats,
    };
    const handle: vk.PhysicalDeviceExternalImageFormatInfo = .{
        .p_next = &formats,
        .handle_type = .{ .dma_buf_ext = true },
    };
    const layout: vk.PhysicalDeviceImageDrmFormatModifierInfoEXT = .{
        .p_next = &handle,
        .drm_format_modifier = modifier,
        .sharing_mode = .exclusive,
    };
    vki.getPhysicalDeviceImageFormatProperties2(pdev, &.{
        .p_next = &layout,
        .format = .r8g8b8a8_unorm,
        .type = .@"2d",
        .tiling = .drm_format_modifier_ext,
        .usage = .{ .color_attachment = true },
        .flags = .{ .mutable_format = true },
    }, &props) catch return null;

    if (!external.external_memory_properties.external_memory_features.exportable) return null;
    return props.image_format_properties.max_extent;
}

fn initDevice(alloc: Allocator, vki: vk.InstanceProxy, candidate: *const Candidate) !vk.DeviceProxy {
    const extensions: []const [*:0]const u8 = if (candidate.modifiers.len > 0)
        &(required_extensions ++ dmabuf_extensions)
    else
        &required_extensions;

    var features_13: vk.PhysicalDeviceVulkan13Features = .{
        .synchronization_2 = .true,
        .dynamic_rendering = .true,
    };
    const features_12: vk.PhysicalDeviceVulkan12Features = .{
        .p_next = &features_13,
        .timeline_semaphore = .true,
    };

    const wrapper = try alloc.create(vk.DeviceWrapper);
    errdefer alloc.destroy(wrapper);
    const handle = try vki.createDevice(candidate.pdev, &.{
        .p_next = &features_12,
        .queue_create_info_count = 1,
        .p_queue_create_infos = &.{.{
            .queue_family_index = candidate.queue_family,
            .queue_count = 1,
            .p_queue_priorities = &.{1},
        }},
        .enabled_extension_count = @intCast(extensions.len),
        .pp_enabled_extension_names = extensions.ptr,
    }, null);
    wrapper.* = .load(handle, vki.wrapper.dispatch.vkGetDeviceProcAddr.?);
    return .init(handle, wrapper);
}

fn deinitDevice(alloc: Allocator, vkd: vk.DeviceProxy) void {
    vkd.destroyDevice(null);
    alloc.destroy(vkd.wrapper);
}

const testing = std.testing;
const fake = @import("fake.zig");

/// A submission that records when it completes relative to others.
const TestSubmission = struct {
    submission: Submission = .{ .callback = &callback },
    log: *Log,
    done: std.Io.Event = .unset,

    const Log = struct {
        // Only used on the completion thread until all submissions are done.
        results: [8]Submission.Result = undefined,
        order: [8]*const TestSubmission = undefined,
        len: usize = 0,
        in_use: bool = false,
    };

    fn callback(submission: *Submission, result: Submission.Result) void {
        const self: *TestSubmission = @fieldParentPtr("submission", submission);
        self.log.results[self.log.len] = result;
        self.log.order[self.log.len] = self;
        self.log.len += 1;
        if (submission.value) |v| {
            if (fake.isInUse(v)) self.log.in_use = true;
        }
        self.done.set(testing.io);
    }
};

test "the device creates one export pipeline on demand" {
    var driver: fake.Driver = undefined;
    try driver.init();
    errdefer driver.abort();
    const device = &driver.device;
    _ = try device.builtinPipelines(.r8g8b8a8_srgb);
    try testing.expect(device.alpha_pipeline == null);
    const first = try device.alphaPipeline();
    fake.fail_after = 0;
    defer fake.fail_after = null;
    try testing.expectEqual(first.pipeline, (try device.alphaPipeline()).pipeline);
    try driver.deinit();
}

test "submissions complete in order, also if they fail" {
    var driver: fake.Driver = undefined;
    try driver.init();
    errdefer driver.abort();
    const device = &driver.device;
    const cmd = fake.command_buffer;

    var results: TestSubmission.Log = .{};
    var submissions: [4]TestSubmission = @splat(.{ .log = &results });
    try driver.start();
    try testing.expect(device.submit(&submissions[0].submission, cmd));
    try testing.expect(!device.submit(&submissions[1].submission, null));
    const submit_fn = driver.wrapper.dispatch.vkQueueSubmit2;
    driver.wrapper.dispatch.vkQueueSubmit2 = &fake.queueSubmit2OutOfMemory;
    try testing.expect(!device.submit(&submissions[2].submission, cmd));
    driver.wrapper.dispatch.vkQueueSubmit2 = submit_fn;
    try testing.expect(device.submit(&submissions[3].submission, cmd));

    // The failed ones have to wait for the first one.
    try testing.io.sleep(.fromMilliseconds(5), .awake);
    try testing.expect(!submissions[1].done.isSet());

    fake.complete(1);
    submissions[2].done.waitUncancelable(testing.io);
    try testing.expect(!submissions[3].done.isSet());
    // A failed submission doesn't use up a timeline value.
    fake.complete(2);
    driver.stop();

    try testing.expectEqualSlices(
        Submission.Result,
        &.{ .complete, .failed, .failed, .complete },
        results.results[0..results.len],
    );
    for (&submissions, results.order[0..results.len]) |*expected, actual| {
        try testing.expectEqual(expected, actual);
    }
    try driver.deinit();
}

test "a host error while waiting doesn't complete a submission" {
    var driver: fake.Driver = undefined;
    try driver.init();
    errdefer driver.abort();
    const device = &driver.device;

    var results: TestSubmission.Log = .{};
    var submission: TestSubmission = .{ .log = &results };
    fake.setWaitResults(&.{ .error_out_of_host_memory, .error_out_of_device_memory });
    try driver.start();
    _ = device.submit(&submission.submission, fake.command_buffer);

    try testing.io.sleep(.fromMilliseconds(50), .awake);
    try testing.expect(!submission.done.isSet());

    fake.complete(1);
    driver.stop();
    try testing.expectEqual(1, results.len);
    try testing.expectEqual(.complete, results.results[0]);
    try driver.deinit();
}

test "losing the device completes everything once" {
    const cmd = fake.command_buffer;

    // The loss is noticed while waiting, or while submitting.
    for ([_]bool{ true, false }) |waiting| {
        var driver: fake.Driver = undefined;
        try driver.init();
        errdefer driver.abort();
        const device = &driver.device;

        var results: TestSubmission.Log = .{};
        var submissions: [3]TestSubmission = @splat(.{ .log = &results });

        if (!waiting) fake.lose();
        // This may have been submitted, even if it's what loses the device.
        const first = device.submit(&submissions[0].submission, cmd);
        const second = device.submit(&submissions[1].submission, cmd);
        try driver.start();
        fake.lose();
        for (submissions[0..2]) |*v| v.done.waitUncancelable(testing.io);
        try testing.expect(first);
        try testing.expectEqual(waiting, second);
        try testing.expect(device.isLost());

        // Nothing is submitted anymore, but this must complete too.
        try testing.expect(!device.submit(&submissions[2].submission, cmd));
        driver.stop();
        try testing.expectEqualSlices(
            Submission.Result,
            &.{ .lost, if (waiting) .lost else .failed, .failed },
            results.results[0..results.len],
        );

        // The loss doesn't mean that the GPU has stopped. `deinit` checks
        // that we waited for everything.
        try testing.expect(!results.in_use);
        try driver.deinit();
    }
}

test "a Vulkan 1.0 loader" {
    const vkb: vk.BaseWrapper = .{ .dispatch = .{} };
    try testing.expectEqual(vk.API_VERSION_1_0.toU32(), try loaderVersion(vkb));
}

test "validation depends on what the layer has" {
    const Stub = struct {
        var layer_count: u32 = 0;
        var extension_count: u32 = 0;

        fn copyName(dst: []u8, name: [:0]const u8) void {
            @memset(dst, 0);
            @memcpy(dst[0..name.len], name);
        }

        fn layers(
            count: *u32,
            out: ?[*]vk.LayerProperties,
        ) callconv(vk.vulkan_call_conv) vk.Result {
            count.* = layer_count;
            if (out) |v| for (v[0..layer_count]) |*layer| {
                copyName(&layer.layer_name, validation_layer);
            };
            return .success;
        }

        fn extensions(
            _: ?[*:0]const u8,
            count: *u32,
            out: ?[*]vk.ExtensionProperties,
        ) callconv(vk.vulkan_call_conv) vk.Result {
            const names = [_][:0]const u8{ "VK_EXT_debug_utils", "VK_EXT_layer_settings" };
            count.* = extension_count;
            if (out) |v| for (v[0..extension_count], names[0..extension_count]) |*ext, name| {
                copyName(&ext.extension_name, name);
            };
            return .success;
        }
    };
    const vkb: vk.BaseWrapper = .{ .dispatch = .{
        .vkEnumerateInstanceLayerProperties = &Stub.layers,
        .vkEnumerateInstanceExtensionProperties = &Stub.extensions,
    } };

    try testing.expectEqual(.none, try Validation.init(testing.allocator, vkb));
    Stub.layer_count = 1;
    for ([_]Validation{ .none, .basic, .sync }, 0..) |expected, n| {
        Stub.extension_count = @intCast(n);
        try testing.expectEqual(expected, try Validation.init(testing.allocator, vkb));
    }
}

test "modifiers are shared if both sides support them" {
    const Stub = struct {
        const all = [_]vk.DrmFormatModifierPropertiesEXT{
            .{ // linear
                .drm_format_modifier = 0,
                .drm_format_modifier_plane_count = 1,
                .drm_format_modifier_tiling_features = drawable,
            },
            .{ // the consumer doesn't support this
                .drm_format_modifier = 1,
                .drm_format_modifier_plane_count = 1,
                .drm_format_modifier_tiling_features = drawable,
            },
            .{ // can't be drawn to
                .drm_format_modifier = 2,
                .drm_format_modifier_plane_count = 1,
                .drm_format_modifier_tiling_features = .{ .sampled_image = true },
            },
            .{ // can't be exported
                .drm_format_modifier = 3,
                .drm_format_modifier_plane_count = 1,
                .drm_format_modifier_tiling_features = drawable,
            },
            .{ // not for our usage at all
                .drm_format_modifier = 4,
                .drm_format_modifier_plane_count = 1,
                .drm_format_modifier_tiling_features = drawable,
            },
            .{ // can't be drawn to as sRGB
                .drm_format_modifier = 6,
                .drm_format_modifier_plane_count = 1,
                .drm_format_modifier_tiling_features = drawable,
            },
            .{
                .drm_format_modifier = 5,
                .drm_format_modifier_plane_count = 2,
                .drm_format_modifier_tiling_features = drawable,
            },
        };
        const drawable: vk.FormatFeatureFlags = .{
            .color_attachment = true,
            .color_attachment_blend = true,
        };

        fn formatProperties(
            _: vk.PhysicalDevice,
            format: vk.Format,
            out: *vk.FormatProperties2,
        ) callconv(vk.vulkan_call_conv) void {
            const list: *vk.DrmFormatModifierPropertiesListEXT = @ptrCast(@alignCast(out.p_next.?));
            list.drm_format_modifier_count = all.len;
            const dst = list.p_drm_format_modifier_properties orelse return;
            @memcpy(dst[0..all.len], &all);
            if (format == .r8g8b8a8_srgb) for (dst[0..all.len]) |*props| {
                if (props.drm_format_modifier == 6) props.drm_format_modifier_tiling_features = .{};
            };
        }

        fn imageFormatProperties(
            _: vk.PhysicalDevice,
            info: *const vk.PhysicalDeviceImageFormatInfo2,
            out: *vk.ImageFormatProperties2,
        ) callconv(vk.vulkan_call_conv) vk.Result {
            const layout: *const vk.PhysicalDeviceImageDrmFormatModifierInfoEXT =
                @ptrCast(@alignCast(info.p_next.?));
            const modifier = layout.drm_format_modifier;
            if (modifier == 4) return .error_format_not_supported;
            const external: *vk.ExternalImageFormatProperties = @ptrCast(@alignCast(out.p_next.?));
            external.external_memory_properties.external_memory_features = .{
                .exportable = modifier != 3,
            };
            out.image_format_properties.max_extent = .{ .width = 10, .height = 20, .depth = 1 };
            return .success;
        }

        fn supports(_: *anyopaque, fourcc: u32, modifier: u64) bool {
            return fourcc == drm_format and modifier != 1;
        }
    };

    const wrapper: vk.InstanceWrapper = .{ .dispatch = .{
        .vkGetPhysicalDeviceFormatProperties2 = &Stub.formatProperties,
        .vkGetPhysicalDeviceImageFormatProperties2 = &Stub.imageFormatProperties,
    } };
    var context: u8 = 0;
    const modifiers = try sharedModifiers(
        testing.allocator,
        .init(fake.instance, &wrapper),
        fake.physical_device,
        .{ .context = &context, .supports = &Stub.supports },
    );
    defer testing.allocator.free(modifiers);
    const extent: vk.Extent3D = .{ .width = 10, .height = 20, .depth = 1 };
    try testing.expectEqualDeep(@as([]const Modifier, &.{
        .{ .modifier = 0, .planes = 1, .max_extent = extent },
        .{ .modifier = 5, .planes = 2, .max_extent = extent },
    }), modifiers);
}

test "device ranking" {
    const linear = fake.modifiers[1..2];
    const tiled = &fake.modifiers;
    try testing.expectEqual(.none, Rank.Sharing.init(&.{}));
    try testing.expectEqual(.linear, Rank.Sharing.init(linear));
    try testing.expectEqual(.tiled, Rank.Sharing.init(tiled));

    // From best to worst.
    const ranks = [_]Rank{
        .{ .sharing = .tiled, .hardware = true },
        .{ .sharing = .tiled, .hardware = false },
        .{ .sharing = .linear, .hardware = true },
        .{ .sharing = .linear, .hardware = false },
        .{ .sharing = .none, .hardware = true },
        .{ .sharing = .none, .hardware = false },
    };
    for (ranks, 0..) |a, i| for (ranks, 0..) |b, j| {
        // Equal ranks aren't better, so the first device wins.
        try testing.expectEqual(i < j, a.betterThan(b));
    };
}
