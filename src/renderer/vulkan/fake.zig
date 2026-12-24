//! A Vulkan driver without a GPU, for tests. It implements only what those
//! need. The tests decide when submitted work is done, and can make any call
//! fail by replacing the function in `Driver.wrapper`.
//!
//! Vulkan functions have no user data, so there is one global state.
const std = @import("std");
const testing = std.testing;
const posix = std.posix;
const vk = @import("vulkan");
const fdpkg = @import("../../lib/compat/fd.zig");
const Device = @import("Device.zig");
const MemoryPool = @import("MemoryPool.zig");

pub const modifiers = [_]Device.Modifier{
    .{
        .modifier = 7,
        .planes = 2,
        .max_extent = .{ .width = 100, .height = 100, .depth = 1 },
    },
    .{
        .modifier = Device.Modifier.linear,
        .planes = 1,
        .max_extent = .{ .width = 1000, .height = 1000, .depth = 1 },
    },
};

/// Handles that Vulkan calls are dispatched on are pointers. The fake driver
/// doesn't use them.
pub const instance: vk.Instance = @ptrFromInt(0x1000);
pub const physical_device: vk.PhysicalDevice = @ptrFromInt(0x1000);
pub const command_buffer: vk.CommandBuffer = @ptrFromInt(0x1000);

/// The number of Vulkan objects that exist.
var live: std.atomic.Value(isize) = .init(0);
var next_handle: std.atomic.Value(u64) = .init(1);

/// The number of calls that create something until one fails, if any.
pub var fail_after: ?usize = null;

/// The modifier of new images.
pub var image_modifier: u64 = 7;

/// The memory that each new image needs, whatever its extent.
pub var image_size: u64 = 1;

/// Each image gets its own pipe. Its write end polls as writable until
/// we fill the pipe, just like an image with no pending GPU reads.
const Pipe = struct { read: ?posix.fd_t, write: posix.fd_t };
var pipes: std.ArrayList(Pipe) = .empty;

/// What all memory is mapped to.
pub var mapped: [2 * MemoryPool.block_size]u8 = undefined;

/// The number of times that memory was allocated, and the type of the last.
pub var allocations: usize = 0;

/// The amount of device memory that exists, and how much can.
pub var live_memory: usize = 0;
pub var max_memory: ?usize = null;
pub var max_memory_error: vk.Result = .error_out_of_device_memory;
pub var last_memory_type: u32 = undefined;

/// The number of copies to textures that were recorded.
pub var copies: usize = 0;

var mutex: std.Io.Mutex = .init;
var cond: std.Io.Condition = .init;
var completed: u64 = 0;
/// The last timeline value that the GPU got, and the last one that is known
/// not to be in use anymore because a wait for it returned.
var submitted: u64 = 0;
var released: u64 = 0;
var lost: bool = false;
var wait_results: []const vk.Result = &.{};

pub const Driver = struct {
    wrapper: vk.DeviceWrapper,
    device: Device,

    /// Whether the completion thread is running.
    running: bool,

    /// Initializes this in place, because the device has pointers to it.
    pub fn init(self: *Driver) !void {
        live.store(0, .monotonic);
        completed = 0;
        submitted = 0;
        released = 0;
        lost = false;
        self.running = false;
        wait_results = &.{};
        fail_after = null;
        image_modifier = 7;
        image_size = 1;
        copies = 0;
        allocations = 0;
        live_memory = 0;
        max_memory = null;
        max_memory_error = .error_out_of_device_memory;
        // A failed test leaves these behind, but its allocator is gone.
        pipes = .empty;

        self.wrapper = .{ .dispatch = .{
            .vkQueueSubmit2 = &queueSubmit2,
            .vkWaitSemaphores = &waitSemaphores,
            .vkCreateShaderModule = &createShaderModule,
            .vkDestroyShaderModule = &destroyShaderModule,
            .vkCreateGraphicsPipelines = &createGraphicsPipelines,
            .vkDestroyPipeline = &destroyPipeline,
            .vkCreateImage = &createImage,
            .vkDestroyImage = &destroyImage,
            .vkGetImageMemoryRequirements = &getImageMemoryRequirements,
            .vkBindImageMemory = &bindImageMemory,
            .vkCreateImageView = &createImageView,
            .vkDestroyImageView = &destroyImageView,
            .vkAllocateMemory = &allocateMemory,
            .vkFreeMemory = &freeMemory,
            .vkGetImageDrmFormatModifierPropertiesEXT = &getImageDrmFormatModifierProperties,
            .vkGetImageSubresourceLayout = &getImageSubresourceLayout,
            .vkGetMemoryFdKHR = &getMemoryFd,
            .vkCreateCommandPool = &createCommandPool,
            .vkDestroyCommandPool = &destroyCommandPool,
            .vkAllocateCommandBuffers = &allocateCommandBuffers,
            .vkResetCommandPool = &resetCommandPool,
            .vkBeginCommandBuffer = &beginCommandBuffer,
            .vkEndCommandBuffer = &endCommandBuffer,
            .vkCmdPipelineBarrier2 = &cmdPipelineBarrier2,
            .vkCmdCopyImageToBuffer = &cmdCopyImageToBuffer,
            .vkCmdCopyBufferToImage = &cmdCopyBufferToImage,
            .vkCreateBuffer = &createBuffer,
            .vkDestroyBuffer = &destroyBuffer,
            .vkGetBufferMemoryRequirements = &getBufferMemoryRequirements,
            .vkBindBufferMemory = &bindBufferMemory,
            .vkMapMemory = &mapMemory,
        } };

        var memory: vk.PhysicalDeviceMemoryProperties = undefined;
        memory.memory_type_count = 1;
        memory.memory_types[0] = .{
            .heap_index = 0,
            .property_flags = .{
                .device_local = true,
                .host_visible = true,
                .host_coherent = true,
            },
        };
        memory.memory_heaps[0] = .{ .size = std.math.maxInt(u64) };
        self.device = .{
            .alloc = testing.allocator,
            .vki = undefined,
            .vkd = .init(@ptrFromInt(0x1000), &self.wrapper),
            .physical_device = physical_device,
            .queue = @ptrFromInt(0x1000),
            .queue_family = 0,
            .memory = memory,
            .max_image_size = 1000,
            .modifiers = &modifiers,
            .memory_pool = .{ .device = &self.device },
            .timeline = @fromBackingInt(1),
            .completion_thread = undefined,
        };
    }

    pub fn start(self: *Driver) !void {
        try Device.Test.start(&self.device);
        self.running = true;
    }

    /// Waits until everything that was submitted has completed.
    pub fn stop(self: *Driver) void {
        Device.Test.stop(&self.device);
        self.running = false;
    }

    /// Neither thread may outlive the stack of a test that failed.
    pub fn abort(self: *Driver) void {
        if (self.running) {
            complete(std.math.maxInt(u64));
            self.stop();
        }
        self.device.fences.stop();
    }

    /// Checks that every object and exported image is gone, and that all work
    /// that the GPU got was waited for.
    pub fn deinit(self: *Driver) !void {
        try testing.expectEqual(submitted, released);
        self.device.deinitPipelines();
        self.device.memory_pool.deinit();
        self.device.fences.deinit(testing.allocator);
        var leaked = false;
        for (pipes.items, 0..) |pipe, i| {
            if (pipe.read != null) setImageBusy(i, false);
            if (closePipe(pipe)) leaked = true;
        }
        pipes.deinit(testing.allocator);
        pipes = .empty;
        try testing.expectEqual(0, liveObjects());
        try testing.expect(!leaked);
    }
};

pub fn liveObjects() isize {
    return live.load(.monotonic);
}

/// Returns whether an exported image is still open. Reading from the pipe only
/// succeeds, with no data, once every fd that can write to it is closed.
fn closePipe(pipe: Pipe) bool {
    // Without a read end we can't tell.
    const read = pipe.read orelse {
        fdpkg.close(pipe.write);
        return false;
    };
    fdpkg.close(pipe.write);
    defer fdpkg.close(read);
    var buf: [1]u8 = undefined;
    return posix.errno(posix.system.read(read, &buf, buf.len)) != .SUCCESS;
}

/// Finish all work up to a timeline value.
pub fn complete(value: u64) void {
    mutex.lockUncancelable(testing.io);
    defer mutex.unlock(testing.io);
    completed = value;
    cond.broadcast(testing.io);
}

/// Lose the device. Work that is submitted now may still reach the GPU.
pub fn lose() void {
    mutex.lockUncancelable(testing.io);
    defer mutex.unlock(testing.io);
    lost = true;
    cond.broadcast(testing.io);
}

/// Whether the GPU may still use anything of the work with a timeline value.
pub fn isInUse(value: u64) bool {
    mutex.lockUncancelable(testing.io);
    defer mutex.unlock(testing.io);
    return value > released;
}

/// Make the next waits return these errors, before they really wait.
pub fn setWaitResults(results: []const vk.Result) void {
    mutex.lockUncancelable(testing.io);
    defer mutex.unlock(testing.io);
    wait_results = results;
}

/// Images are numbered in export order.
pub fn setImageBusy(index: usize, busy: bool) void {
    const pipe = pipes.items[index];
    var buf: [4096]u8 = @splat(0);
    while (true) {
        const rc = if (busy)
            posix.system.write(pipe.write, &buf, buf.len)
        else
            posix.system.read(pipe.read.?, &buf, buf.len);
        if (posix.errno(rc) != .SUCCESS) return;
    }
}

/// Make polling an image return an error, for good.
pub fn breakImage(index: usize) void {
    const pipe = &pipes.items[index];
    fdpkg.close(pipe.read.?);
    pipe.read = null;
}

fn create(out: anytype) vk.Result {
    if (fail_after) |*n| {
        if (n.* == 0) return .error_out_of_device_memory;
        n.* -= 1;
    }
    out.* = @fromBackingInt(next_handle.fetchAdd(1, .monotonic));
    _ = live.fetchAdd(1, .monotonic);
    return .success;
}

fn destroy(handle: anytype) void {
    if (handle != .null) _ = live.fetchSub(1, .monotonic);
}

const cc = vk.vulkan_call_conv;
const Callbacks = ?*const vk.AllocationCallbacks;

fn queueSubmit2(_: vk.Queue, _: u32, infos: ?[*]const vk.SubmitInfo2, _: vk.Fence) callconv(cc) vk.Result {
    mutex.lockUncancelable(testing.io);
    defer mutex.unlock(testing.io);
    submitted = infos.?[0].p_signal_semaphore_infos.?[0].value;
    return if (lost) .error_device_lost else .success;
}

pub fn queueSubmit2OutOfMemory(_: vk.Queue, _: u32, _: ?[*]const vk.SubmitInfo2, _: vk.Fence) callconv(cc) vk.Result {
    return .error_out_of_host_memory;
}

fn waitSemaphores(_: vk.Device, info: *const vk.SemaphoreWaitInfo, _: u64) callconv(cc) vk.Result {
    mutex.lockUncancelable(testing.io);
    defer mutex.unlock(testing.io);
    while (true) {
        if (wait_results.len > 0) {
            defer wait_results = wait_results[1..];
            return wait_results[0];
        }
        if (lost or completed >= info.p_values[0]) {
            released = @max(released, info.p_values[0]);
            return if (lost) .error_device_lost else .success;
        }
        cond.waitUncancelable(testing.io, &mutex);
    }
}

fn createShaderModule(_: vk.Device, _: *const vk.ShaderModuleCreateInfo, _: Callbacks, out: *vk.ShaderModule) callconv(cc) vk.Result {
    return create(out);
}

fn destroyShaderModule(_: vk.Device, module: vk.ShaderModule, _: Callbacks) callconv(cc) void {
    destroy(module);
}

fn createGraphicsPipelines(_: vk.Device, _: vk.PipelineCache, count: u32, _: [*]const vk.GraphicsPipelineCreateInfo, _: Callbacks, out: [*]vk.Pipeline) callconv(cc) vk.Result {
    std.debug.assert(count == 1);
    return create(&out[0]);
}

fn destroyPipeline(_: vk.Device, pipeline: vk.Pipeline, _: Callbacks) callconv(cc) void {
    destroy(pipeline);
}

fn createImage(_: vk.Device, _: *const vk.ImageCreateInfo, _: Callbacks, out: *vk.Image) callconv(cc) vk.Result {
    return create(out);
}

fn destroyImage(_: vk.Device, image: vk.Image, _: Callbacks) callconv(cc) void {
    destroy(image);
}

fn getImageMemoryRequirements(_: vk.Device, _: vk.Image, out: *vk.MemoryRequirements) callconv(cc) void {
    out.* = .{ .size = image_size, .alignment = 1, .memory_type_bits = 1 };
}

fn bindImageMemory(_: vk.Device, _: vk.Image, _: vk.DeviceMemory, _: vk.DeviceSize) callconv(cc) vk.Result {
    return .success;
}

fn createImageView(_: vk.Device, _: *const vk.ImageViewCreateInfo, _: Callbacks, out: *vk.ImageView) callconv(cc) vk.Result {
    return create(out);
}

fn destroyImageView(_: vk.Device, view: vk.ImageView, _: Callbacks) callconv(cc) void {
    destroy(view);
}

fn allocateMemory(_: vk.Device, info: *const vk.MemoryAllocateInfo, _: Callbacks, out: *vk.DeviceMemory) callconv(cc) vk.Result {
    if (max_memory) |max| if (live_memory >= max) return max_memory_error;
    allocations += 1;
    last_memory_type = info.memory_type_index;
    const result = create(out);
    if (result == .success) live_memory += 1;
    return result;
}

fn freeMemory(_: vk.Device, memory: vk.DeviceMemory, _: Callbacks) callconv(cc) void {
    if (memory != .null) live_memory -= 1;
    destroy(memory);
}

fn getImageDrmFormatModifierProperties(_: vk.Device, _: vk.Image, out: *vk.ImageDrmFormatModifierPropertiesEXT) callconv(cc) vk.Result {
    out.drm_format_modifier = image_modifier;
    return .success;
}

fn getImageSubresourceLayout(_: vk.Device, _: vk.Image, _: *const vk.ImageSubresource, out: *vk.SubresourceLayout) callconv(cc) void {
    out.* = .{ .offset = 0, .size = 1, .row_pitch = 1, .array_pitch = 0, .depth_pitch = 0 };
}

fn getMemoryFd(_: vk.Device, _: *const vk.MemoryGetFdInfoKHR, out: *c_int) callconv(cc) vk.Result {
    pipes.ensureUnusedCapacity(testing.allocator, 1) catch return .error_out_of_host_memory;
    const fds = fdpkg.pipe2(.{ .NONBLOCK = true, .CLOEXEC = true }) catch return .error_too_many_objects;
    const rc = posix.system.fcntl(fds[1], posix.F.DUPFD_CLOEXEC, @as(c_int, 0));
    if (posix.errno(rc) != .SUCCESS) {
        for (fds) |fd| fdpkg.close(fd);
        return .error_too_many_objects;
    }
    pipes.appendAssumeCapacity(.{ .read = fds[0], .write = fds[1] });
    out.* = @intCast(rc);
    return .success;
}

pub fn getMemoryFdUnknown(_: vk.Device, _: *const vk.MemoryGetFdInfoKHR, _: *c_int) callconv(cc) vk.Result {
    return .error_unknown;
}

fn createCommandPool(_: vk.Device, _: *const vk.CommandPoolCreateInfo, _: Callbacks, out: *vk.CommandPool) callconv(cc) vk.Result {
    return create(out);
}

fn destroyCommandPool(_: vk.Device, pool: vk.CommandPool, _: Callbacks) callconv(cc) void {
    destroy(pool);
}

fn allocateCommandBuffers(_: vk.Device, _: *const vk.CommandBufferAllocateInfo, out: [*]vk.CommandBuffer) callconv(cc) vk.Result {
    out[0] = command_buffer;
    return .success;
}

fn resetCommandPool(_: vk.Device, _: vk.CommandPool, _: vk.CommandPoolResetFlags) callconv(cc) vk.Result {
    return .success;
}

fn beginCommandBuffer(_: vk.CommandBuffer, _: *const vk.CommandBufferBeginInfo) callconv(cc) vk.Result {
    return .success;
}

pub fn beginCommandBufferOutOfMemory(_: vk.CommandBuffer, _: *const vk.CommandBufferBeginInfo) callconv(cc) vk.Result {
    return .error_out_of_host_memory;
}

fn endCommandBuffer(_: vk.CommandBuffer) callconv(cc) vk.Result {
    return .success;
}

pub fn endCommandBufferOutOfMemory(_: vk.CommandBuffer) callconv(cc) vk.Result {
    return .error_out_of_host_memory;
}

fn cmdPipelineBarrier2(_: vk.CommandBuffer, _: *const vk.DependencyInfo) callconv(cc) void {}

fn cmdCopyImageToBuffer(_: vk.CommandBuffer, _: vk.Image, _: vk.ImageLayout, _: vk.Buffer, _: u32, _: [*]const vk.BufferImageCopy) callconv(cc) void {}

fn cmdCopyBufferToImage(_: vk.CommandBuffer, _: vk.Buffer, _: vk.Image, _: vk.ImageLayout, n: u32, _: [*]const vk.BufferImageCopy) callconv(cc) void {
    copies += n;
}

pub fn createBuffer(_: vk.Device, _: *const vk.BufferCreateInfo, _: Callbacks, out: *vk.Buffer) callconv(cc) vk.Result {
    return create(out);
}

fn destroyBuffer(_: vk.Device, buffer: vk.Buffer, _: Callbacks) callconv(cc) void {
    destroy(buffer);
}

fn getBufferMemoryRequirements(_: vk.Device, _: vk.Buffer, out: *vk.MemoryRequirements) callconv(cc) void {
    out.* = .{ .size = 1, .alignment = 1, .memory_type_bits = std.math.maxInt(u32) };
}

fn bindBufferMemory(_: vk.Device, _: vk.Buffer, _: vk.DeviceMemory, _: vk.DeviceSize) callconv(cc) vk.Result {
    return .success;
}

fn mapMemory(_: vk.Device, _: vk.DeviceMemory, _: vk.DeviceSize, _: vk.DeviceSize, _: vk.MemoryMapFlags, out: *?*anyopaque) callconv(cc) vk.Result {
    out.* = &mapped;
    return .success;
}
