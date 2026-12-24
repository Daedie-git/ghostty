const std = @import("std");
const vk = @import("vulkan");
const global = @import("../../global.zig");
const Context = @import("Context.zig");
const Device = @import("Device.zig");
const MemoryPool = @import("MemoryPool.zig");

const log = std.log.scoped(.vulkan);

/// Options for initializing a buffer.
pub const Options = struct {
    ctx: *Context,
};

/// The part of a `vk.Buffer` that a `Buffer` uses.
pub const Slice = struct {
    buffer: vk.Buffer,
    offset: u64,
    size: u64,
};

/// A buffer with its own memory, which stays mapped for as long as the buffer
/// exists.
pub const MappedBuffer = struct {
    pub const Options = struct {
        device: *Device,
        usage: vk.BufferUsageFlags,
    };

    buffer: vk.Buffer,
    memory: vk.DeviceMemory,
    data: []u8,

    pub fn init(
        opts: MappedBuffer.Options,
        size: usize,
        required: vk.MemoryPropertyFlags,
        preferred: vk.MemoryPropertyFlags,
    ) !MappedBuffer {
        const io = global.io();
        const pool = &opts.device.memory_pool;
        pool.mutex.lockUncancelable(io);
        defer pool.mutex.unlock(io);
        return try initLocked(opts, size, required, preferred);
    }

    /// Like `init`, but the caller has locked the mutex of the memory pool.
    pub fn initLocked(
        opts: MappedBuffer.Options,
        size: usize,
        required: vk.MemoryPropertyFlags,
        preferred: vk.MemoryPropertyFlags,
    ) !MappedBuffer {
        const vkd = opts.device.vkd;
        const buffer = try vkd.createBuffer(&.{
            .size = size,
            .usage = opts.usage,
            .sharing_mode = .exclusive,
        }, null);
        errdefer vkd.destroyBuffer(buffer, null);

        const memory = try opts.device.allocateLocked(
            vkd.getBufferMemoryRequirements(buffer),
            required.merge(.{ .host_visible = true }),
            preferred,
            null,
        );
        errdefer vkd.freeMemory(memory, null);
        try vkd.bindBufferMemory(buffer, memory, 0);
        const data = try vkd.mapMemory(memory, 0, vk.WHOLE_SIZE, .{});

        return .{
            .buffer = buffer,
            .memory = memory,
            .data = @as([*]u8, @ptrCast(data.?))[0..size],
        };
    }

    pub fn deinit(self: MappedBuffer, vkd: vk.DeviceProxy) void {
        vkd.destroyBuffer(self.buffer, null);
        // This also unmaps the memory.
        vkd.freeMemory(self.memory, null);
    }
};

/// Vulkan data storage for a certain set of equal types. This is usually
/// used for vertex buffers, etc. This helpful wrapper makes it easy to
/// prealloc, shrink, grow, sync, buffers with Vulkan.
///
/// The GPU reads the buffer directly from the memory we write to, so it must
/// not be changed while a frame that uses it is being drawn. The buffers in
/// the generic renderer's frame states satisfy this, because it waits for the
/// frame before it reuses the state.
pub fn Buffer(comptime T: type) type {
    return struct {
        const Self = @This();

        /// What to use this as in a render pass.
        buffer: Slice,
        memory: MemoryPool.Allocation,

        /// Options this buffer was allocated with.
        opts: Options,

        /// Current allocated length of the data store.
        /// Note this is the number of `T`s, not the size in bytes.
        len: usize,

        /// Initialize a buffer with the given length pre-allocated.
        pub fn init(opts: Options, len: usize) !Self {
            // Vulkan has no empty buffers.
            const actual_len = @max(len, 1);
            const size = actual_len * @sizeOf(T);
            const memory = opts.ctx.createBuffer(.frame, size) catch |err| {
                log.warn("failed to create a buffer err={}", .{err});
                return err;
            };
            return .{
                .buffer = .{
                    .buffer = memory.block.buffer.?.buffer,
                    .offset = memory.offset,
                    .size = size,
                },
                .memory = memory,
                .opts = opts,
                .len = actual_len,
            };
        }

        /// Init the buffer filled with the given data.
        pub fn initFill(opts: Options, data: []const T) !Self {
            const self: Self = try .init(opts, data.len);
            self.write(0, data);
            return self;
        }

        /// This can be called while a frame that uses the buffer is being
        /// drawn.
        pub fn deinit(self: Self) void {
            self.opts.ctx.retire(.{ .buffer = self.memory });
        }

        /// Sync new contents to the buffer. The data is expected to be the
        /// complete contents of the buffer. If the amount of data is larger
        /// than the buffer length, the buffer will be reallocated.
        ///
        /// If the amount of data is smaller than the buffer length, the
        /// remaining data in the buffer is left untouched.
        pub fn sync(self: *Self, data: []const T) !void {
            try self.ensureLen(data.len);
            self.write(0, data);
        }

        /// Like Buffer.sync but takes data from an array of ArrayLists,
        /// rather than a single array. Returns the number of items synced.
        pub fn syncFromArrayLists(self: *Self, lists: []const std.ArrayList(T)) !usize {
            var total_len: usize = 0;
            for (lists) |list| total_len += list.items.len;
            try self.ensureLen(total_len);

            var i: usize = 0;
            for (lists) |list| {
                self.write(i, list.items);
                i += list.items.len;
            }

            return total_len;
        }

        /// Reallocate the buffer if it can't hold `len` items. This loses its
        /// contents.
        fn ensureLen(self: *Self, len: usize) !void {
            if (len <= self.len) return;

            // Allocate double what we require. Keep the old buffer if this
            // fails.
            const new: Self = try .init(self.opts, len * 2);
            self.deinit();
            self.* = new;
        }

        fn write(self: Self, start: usize, data: []const T) void {
            const bytes = std.mem.sliceAsBytes(data);
            @memcpy(self.memory.data()[start * @sizeOf(T) ..][0..bytes.len], bytes);
        }
    };
}
