//! Device memory for the textures and buffers of all surfaces.
//!
//! Device memory is slow to allocate, and drivers limit the number of
//! allocations. So we allocate blocks of it that resources get a part of,
//! except for large resources, which have a block to themselves.
//!
//! A video is a large image that is replaced all the time, by one of the same
//! size. So we keep one empty large block of each kind for the next one. Other
//! resources can't use it, and once it's old it's released by the next render
//! thread that wakes up (see `trim`).
//!
//! Textures and buffers never share a block. Otherwise we'd have to keep them
//! `bufferImageGranularity` apart. Because of that a block for buffers can be
//! one big `vk.Buffer`, and then a new buffer doesn't need any Vulkan call.
//!
//! This doesn't know what the GPU is using. Memory must only be freed once
//! it's done with it, see `Context.retire`.
//!
//! The images that we export aren't in here, because each needs memory that
//! can be exported by itself.
const MemoryPool = @This();

const std = @import("std");
const assert = @import("../../quirks.zig").inlineAssert;
const Allocator = std.mem.Allocator;
const vk = @import("vulkan");
const global = @import("../../global.zig");
const Device = @import("Device.zig");
const MappedBuffer = @import("buffer.zig").MappedBuffer;

/// A surface needs 2.5 MiB for font atlases of the initial size.
pub const block_size = 8 * 1024 * 1024;

/// If a new block is needed for something larger than this it gets a block of
/// just its size, because the rest of a shared one wouldn't be of much use.
const max_shared_size = block_size / 2;

/// How long an empty large block is worth keeping. This only has to be longer
/// than the time between two pictures of a video, also if some come late.
pub const max_spare_age: std.Io.Duration = .fromSeconds(1);

/// The alignment of all buffers. Vulkan doesn't allow devices to require more
/// than this for uniform and storage buffers, which are the strictest.
const buffer_alignment = 256;

pub const Kind = enum {
    texture,

    /// Buffers that are written by the CPU for each frame, and that shaders
    /// read directly.
    frame,

    /// Buffers that texture data is copied from.
    staging,
};

device: *Device,

/// Protects the blocks.
mutex: std.Io.Mutex = .init,
blocks: std.EnumArray(Kind, std.ArrayList(*Block)) = .initFill(.empty),

pub const Allocation = struct {
    kind: Kind,
    block: *Block,
    offset: u64,
    size: u64,

    /// The contents of a buffer. This may be slow to read.
    pub fn data(self: Allocation) []u8 {
        return self.block.buffer.?.data[@intCast(self.offset)..][0..@intCast(self.size)];
    }
};

const Block = struct {
    memory: vk.DeviceMemory,

    /// Spans the whole block. Null if the block is for textures.
    buffer: ?MappedBuffer,

    /// The bit of the memory type in `vk.MemoryRequirements`.
    memory_type_bit: u32,
    size: u64,
    ranges: Ranges,

    /// When the block became empty. Only valid for a large block that is.
    freed: std.Io.Timestamp = undefined,

    /// Whether this was allocated for one large resource.
    fn isLarge(self: *const Block) bool {
        return self.size != block_size;
    }
};

/// All memory must have been freed.
pub fn deinit(self: *MemoryPool) void {
    for (&self.blocks.values) |*blocks| {
        for (blocks.items) |block| {
            assert(block.ranges.used == 0);
            self.destroyBlock(block);
        }
        blocks.deinit(self.device.alloc);
    }
    self.* = undefined;
}

/// Allocate memory for a texture and bind it.
pub fn allocTexture(self: *MemoryPool, image: vk.Image) !Allocation {
    const vkd = self.device.vkd;
    const requirements = vkd.getImageMemoryRequirements(image);
    const result = try self.alloc(.texture, requirements);
    errdefer self.free(result);
    try vkd.bindImageMemory(image, result.block.memory, result.offset);
    return result;
}

/// Allocate a buffer, which may be larger than `size`.
pub fn allocBuffer(self: *MemoryPool, kind: Kind, size: usize) !Allocation {
    assert(kind != .texture);
    return try self.alloc(kind, .{
        .size = std.mem.alignForward(u64, size, buffer_alignment),
        .alignment = buffer_alignment,
        // All blocks for the same kind of buffer are the same.
        .memory_type_bits = std.math.maxInt(u32),
    });
}

pub fn free(self: *MemoryPool, allocation: Allocation) void {
    const io = global.io();
    self.mutex.lockUncancelable(io);
    defer self.mutex.unlock(io);

    const block = allocation.block;
    block.ranges.free(allocation.offset, allocation.size);
    if (block.ranges.used > 0) return;

    // Keep one empty block, or a resource that comes and goes could allocate
    // a block each time. That's what every upload does with staging memory.
    //
    // The same goes for large blocks, but there we keep the newest, because
    // that is the size that the next one most likely has too.
    if (block.isLarge()) block.freed = .now(io, .awake);
    const blocks = self.blocks.getPtr(allocation.kind);
    const older = for (blocks.items, 0..) |other, i| {
        if (other != block and
            other.ranges.used == 0 and
            other.isLarge() == block.isLarge()) break i;
    } else return;
    self.destroyBlock(blocks.swapRemove(older));
}

/// Release the empty large blocks that nothing used for at least `max_age`.
///
/// There is no timer for this, so an age isn't a deadline. It's called whenever
/// a visible surface wakes up to draw, even if there turns out to be nothing
/// new, and when a surface is hidden or closed. If all of them stay idle after
/// an image, then a block of its size stays for the texture and for the upload.
/// For Kitty images, which have at most 10000 by 10000 pixels, that's at most
/// 381 MiB each. All surfaces together keep only these two, and they're also
/// released if we otherwise couldn't allocate memory (see `releaseUnused`).
pub fn trim(self: *MemoryPool, max_age: std.Io.Duration) void {
    const io = global.io();
    self.mutex.lockUncancelable(io);
    defer self.mutex.unlock(io);
    for (&self.blocks.values) |*blocks| {
        // There is at most one, see `free`.
        const i = for (blocks.items, 0..) |block, i| {
            if (block.isLarge() and block.ranges.used == 0) break i;
        } else continue;
        const age = blocks.items[i].freed.durationTo(.now(io, .awake));
        if (age.nanoseconds < max_age.nanoseconds) continue;
        self.destroyBlock(blocks.swapRemove(i));
    }
}

/// Release every empty block. The mutex must be locked. Returns whether there
/// was any.
pub fn releaseUnused(self: *MemoryPool) bool {
    var released = false;
    for (&self.blocks.values) |*blocks| {
        var i = blocks.items.len;
        while (i > 0) {
            i -= 1;
            if (blocks.items[i].ranges.used > 0) continue;
            self.destroyBlock(blocks.swapRemove(i));
            released = true;
        }
    }
    return released;
}

fn alloc(
    self: *MemoryPool,
    kind: Kind,
    requirements: vk.MemoryRequirements,
) !Allocation {
    // Also keep this locked while we create a block. Otherwise another surface
    // could create one at the same time, instead of using the rest of ours.
    const io = global.io();
    self.mutex.lockUncancelable(io);
    defer self.mutex.unlock(io);

    const blocks = self.blocks.getPtr(kind);
    for (blocks.items) |block| {
        if (requirements.memory_type_bits & block.memory_type_bit == 0) continue;
        // Anything smaller would keep all of it from being released.
        if (block.isLarge() and block.size != requirements.size) continue;
        const offset = try block.ranges.alloc(
            self.device.alloc,
            requirements.size,
            requirements.alignment,
        ) orelse continue;
        return .{ .kind = kind, .block = block, .offset = offset, .size = requirements.size };
    }

    try blocks.ensureUnusedCapacity(self.device.alloc, 1);
    const block = try self.createBlock(
        kind,
        if (requirements.size > max_shared_size) requirements.size else block_size,
        requirements.memory_type_bits,
    );
    errdefer self.destroyBlock(block);
    // An empty block has room at any alignment, because it starts at 0.
    const offset = (try block.ranges.alloc(
        self.device.alloc,
        requirements.size,
        requirements.alignment,
    )).?;
    blocks.appendAssumeCapacity(block);
    return .{ .kind = kind, .block = block, .offset = offset, .size = requirements.size };
}

fn createBlock(self: *MemoryPool, kind: Kind, size: u64, memory_type_bits: u32) !*Block {
    const device = self.device;
    const block = try device.alloc.create(Block);
    errdefer device.alloc.destroy(block);

    var ranges: Ranges = try .init(device.alloc, size);
    errdefer ranges.deinit(device.alloc);

    const usage: vk.BufferUsageFlags = switch (kind) {
        .texture => {
            const preferred: vk.MemoryPropertyFlags = .{ .device_local = true };
            const memory_type = try device.chooseMemoryType(memory_type_bits, .{}, preferred);
            const memory_type_bit = @as(u32, 1) << @intCast(memory_type);
            block.* = .{
                .memory = try device.allocateLocked(.{
                    .size = size,
                    .alignment = 1,
                    .memory_type_bits = memory_type_bit,
                }, .{}, preferred, null),
                .buffer = null,
                .memory_type_bit = memory_type_bit,
                .size = size,
                .ranges = ranges,
            };
            return block;
        },
        .frame => .{ .vertex_buffer = true, .uniform_buffer = true, .storage_buffer = true },
        .staging => .{ .transfer_src = true },
    };

    const buffer: MappedBuffer = try .initLocked(
        .{ .device = device, .usage = usage },
        @intCast(size),
        // Every device has such memory. It means that our writes don't have
        // to be flushed.
        .{ .host_coherent = true },
        .{},
    );
    block.* = .{
        .memory = buffer.memory,
        .buffer = buffer,
        .memory_type_bit = std.math.maxInt(u32),
        .size = size,
        .ranges = ranges,
    };
    return block;
}

fn destroyBlock(self: *MemoryPool, block: *Block) void {
    const device = self.device;
    if (block.buffer) |buffer|
        buffer.deinit(device.vkd)
    else
        device.vkd.freeMemory(block.memory, null);
    block.ranges.deinit(device.alloc);
    device.alloc.destroy(block);
}

/// The free parts of a block.
const Ranges = struct {
    /// Sorted by offset. There is always something in use between two of
    /// these, so there is at most one more than there are allocations.
    unused: std.ArrayList(Range),

    /// The number of allocations.
    used: usize = 0,

    const Range = struct {
        start: u64,
        end: u64,
    };

    fn init(gpa: Allocator, size: u64) Allocator.Error!Ranges {
        var unused: std.ArrayList(Range) = try .initCapacity(gpa, 1);
        unused.appendAssumeCapacity(.{ .start = 0, .end = size });
        return .{ .unused = unused };
    }

    fn deinit(self: *Ranges, gpa: Allocator) void {
        self.unused.deinit(gpa);
    }

    /// Returns the offset, or null if there is no room.
    fn alloc(self: *Ranges, gpa: Allocator, size: u64, alignment: u64) Allocator.Error!?u64 {
        // This is also enough for `free`, which can't fail.
        try self.unused.ensureTotalCapacity(gpa, self.used + 2);

        for (self.unused.items, 0..) |*range, i| {
            const start = std.mem.alignForward(u64, range.start, alignment);
            const end = start + size;
            if (end > range.end) continue;

            const before: Range = .{ .start = range.start, .end = start };
            const after: Range = .{ .start = end, .end = range.end };
            if (before.start == before.end and after.start == after.end) {
                _ = self.unused.orderedRemove(i);
            } else if (before.start == before.end) {
                range.* = after;
            } else {
                range.* = before;
                if (after.start != after.end) self.unused.insertAssumeCapacity(i + 1, after);
            }

            self.used += 1;
            return start;
        }

        return null;
    }

    fn free(self: *Ranges, start: u64, size: u64) void {
        const items = self.unused.items;
        const end = start + size;
        const i = for (items, 0..) |range, i| {
            if (range.start >= end) break i;
        } else items.len;

        const joins_previous = i > 0 and items[i - 1].end == start;
        const joins_next = i < items.len and items[i].start == end;
        if (joins_previous and joins_next) {
            items[i - 1].end = items[i].end;
            _ = self.unused.orderedRemove(i);
        } else if (joins_previous) {
            items[i - 1].end = end;
        } else if (joins_next) {
            items[i].start = start;
        } else {
            self.unused.insertAssumeCapacity(i, .{ .start = start, .end = end });
        }
        self.used -= 1;
    }
};

const testing = std.testing;
const fake = @import("fake.zig");

test "Ranges joins what is freed" {
    // Free in every order. In the end nothing may remain split.
    for ([_][3]usize{
        .{ 0, 1, 2 }, .{ 0, 2, 1 }, .{ 1, 0, 2 }, .{ 1, 2, 0 }, .{ 2, 0, 1 }, .{ 2, 1, 0 },
    }) |order| {
        var ranges: Ranges = try .init(testing.allocator, 30);
        defer ranges.deinit(testing.allocator);
        for (0..3) |i| {
            try testing.expectEqual(i * 10, (try ranges.alloc(testing.allocator, 10, 1)).?);
        }
        try testing.expectEqual(null, try ranges.alloc(testing.allocator, 1, 1));

        for (order) |i| ranges.free(i * 10, 10);
        try testing.expectEqual(0, ranges.used);
        try testing.expectEqualSlices(
            Ranges.Range,
            &.{.{ .start = 0, .end = 30 }},
            ranges.unused.items,
        );
    }
}

test "Ranges aligns without losing what it skips" {
    var ranges: Ranges = try .init(testing.allocator, 64);
    defer ranges.deinit(testing.allocator);

    try testing.expectEqual(0, (try ranges.alloc(testing.allocator, 3, 1)).?);
    try testing.expectEqual(16, (try ranges.alloc(testing.allocator, 16, 16)).?);
    try testing.expectEqual(3, (try ranges.alloc(testing.allocator, 13, 1)).?);
    // There are 32 bytes left, but not at this alignment.
    try testing.expectEqual(null, try ranges.alloc(testing.allocator, 32, 64));
    try testing.expectEqual(32, (try ranges.alloc(testing.allocator, 32, 32)).?);
    try testing.expectEqual(0, ranges.unused.items.len);
}

test "Ranges never overlap" {
    const Used = struct { start: u64, size: u64 };
    var used: std.ArrayList(Used) = .empty;
    defer used.deinit(testing.allocator);
    var ranges: Ranges = try .init(testing.allocator, 4096);
    defer ranges.deinit(testing.allocator);

    var prng: std.Random.DefaultPrng = .init(0);
    const random = prng.random();
    for (0..10_000) |_| {
        if (random.boolean()) {
            const size = random.intRangeAtMost(u64, 1, 300);
            const alignment = @as(u64, 1) << random.uintLessThan(u6, 9);
            const start = try ranges.alloc(testing.allocator, size, alignment) orelse continue;
            try testing.expect(start % alignment == 0);
            try testing.expect(start + size <= 4096);
            for (used.items) |other| {
                try testing.expect(start + size <= other.start or other.start + other.size <= start);
            }
            try used.append(testing.allocator, .{ .start = start, .size = size });
        } else if (used.items.len > 0) {
            const v = used.swapRemove(random.uintLessThan(usize, used.items.len));
            ranges.free(v.start, v.size);
        }

        // Everything is either used or not.
        var total: u64 = 0;
        for (used.items) |v| total += v.size;
        for (ranges.unused.items) |v| total += v.end - v.start;
        try testing.expectEqual(4096, total);
        try testing.expectEqual(used.items.len, ranges.used);
        try testing.expect(ranges.unused.items.len <= ranges.used + 1);
    }
}

test "buffers share a block until it's full" {
    var driver: fake.Driver = undefined;
    try driver.init();
    const pool = &driver.device.memory_pool;

    // A block for buffers is a buffer and its memory.
    const first = try pool.allocBuffer(.frame, 1);
    const second = try pool.allocBuffer(.frame, 1);
    try testing.expectEqual(first.block, second.block);
    try testing.expect(first.offset != second.offset);
    try testing.expectEqual(0, second.offset % buffer_alignment);
    try testing.expectEqual(2, fake.liveObjects());

    // Other kinds don't share it.
    const staging = try pool.allocBuffer(.staging, 1);
    try testing.expect(staging.block != first.block);
    try testing.expectEqual(4, fake.liveObjects());

    const half = try pool.allocBuffer(.frame, block_size / 2);
    try testing.expectEqual(first.block, half.block);
    const other_half = try pool.allocBuffer(.frame, block_size / 2);
    try testing.expect(first.block != other_half.block);

    for ([_]Allocation{ first, second, staging, half, other_half }) |v| pool.free(v);
    try driver.deinit();
}

test "one empty block of each kind is kept" {
    var driver: fake.Driver = undefined;
    try driver.init();
    const pool = &driver.device.memory_pool;

    var allocations: [4]Allocation = undefined;
    for (&allocations) |*v| v.* = try pool.allocBuffer(.staging, block_size / 2);
    try testing.expectEqual(4, fake.liveObjects());
    for (allocations) |v| pool.free(v);
    try testing.expectEqual(2, fake.liveObjects());

    // Using it again doesn't allocate anything.
    fake.fail_after = 0;
    for (0..3) |_| pool.free(try pool.allocBuffer(.staging, 1));
    fake.fail_after = null;

    try driver.deinit();
}

test "one empty large block of each kind is kept for a while" {
    var driver: fake.Driver = undefined;
    try driver.init();
    const pool = &driver.device.memory_pool;
    const size = block_size + buffer_alignment;

    // However many there were, only the last one stays.
    var allocations: [3]Allocation = undefined;
    for (&allocations, 0..) |*v, i| v.* = try pool.allocBuffer(.staging, size * (i + 1));
    try testing.expectEqual(6, fake.liveObjects());
    for (allocations) |v| pool.free(v);
    try testing.expectEqual(2, fake.liveObjects());

    // Nothing smaller can use it.
    const small = try pool.allocBuffer(.staging, 1);
    try testing.expect(!small.block.isLarge());
    try testing.expectEqual(4, fake.liveObjects());

    // The next one of the same size does use it.
    const large = try pool.allocBuffer(.staging, size);
    pool.free(large);
    fake.fail_after = 0;
    for (0..3) |_| {
        const again = try pool.allocBuffer(.staging, size);
        try testing.expectEqual(large.block, again.block);
        // One that is used isn't released.
        pool.trim(.zero);
        pool.free(again);
    }

    // A large block and a shared one can both be empty.
    pool.free(small);
    try testing.expectEqual(4, fake.liveObjects());
    fake.fail_after = null;

    pool.trim(.fromSeconds(3600));
    try testing.expectEqual(4, fake.liveObjects());
    pool.trim(.zero);
    try testing.expectEqual(2, fake.liveObjects());

    try driver.deinit();
}

test "memory that nothing uses is never in the way" {
    var driver: fake.Driver = undefined;
    try driver.init();
    const pool = &driver.device.memory_pool;
    const large = block_size + buffer_alignment;
    fake.image_size = 2 * large;

    // Whatever is empty, whatever needs memory, and whichever kind runs out.
    for (0..8) |i| {
        fake.max_memory_error = if (i < 4) .error_out_of_device_memory else .error_out_of_host_memory;
        const used = try pool.allocBuffer(.frame, 1);
        const shared = try pool.allocBuffer(.staging, 1);
        pool.free(try pool.allocBuffer(.staging, large));
        pool.free(shared);
        try testing.expectEqual(3, fake.live_memory);

        fake.max_memory = 2;
        defer fake.max_memory = null;
        switch (i % 4) {
            0 => pool.free(try pool.allocBuffer(.staging, 2 * large)),
            1 => pool.free(try pool.allocBuffer(.frame, 2 * large)),
            2 => pool.free(try pool.allocTexture(@fromBackingInt(1))),
            // This isn't from the pool, like what we draw to.
            3 => {
                const buffer: MappedBuffer = try .init(
                    .{ .device = &driver.device, .usage = .{ .transfer_dst = true } },
                    1,
                    .{},
                    .{},
                );
                buffer.deinit(driver.device.vkd);
            },
            else => unreachable,
        }
        pool.free(used);
        pool.trim(.zero);
    }

    try driver.deinit();
}

test "surfaces that need memory at the same time share a block" {
    const S = struct {
        var pool: *MemoryPool = undefined;
        var has_run = false;
        var other: ?Allocation = null;

        /// Another surface needs memory while the first creates its block. It
        /// gets it here, unless it has to wait for the first.
        fn createBuffer(
            device: vk.Device,
            info: *const vk.BufferCreateInfo,
            callbacks: ?*const vk.AllocationCallbacks,
            out: *vk.Buffer,
        ) callconv(vk.vulkan_call_conv) vk.Result {
            if (!has_run and pool.mutex.tryLock()) {
                pool.mutex.unlock(testing.io);
                has_run = true;
                other = pool.allocBuffer(.frame, 1) catch return .error_out_of_host_memory;
            }
            return fake.createBuffer(device, info, callbacks, out);
        }
    };

    var driver: fake.Driver = undefined;
    try driver.init();
    const pool = &driver.device.memory_pool;
    S.pool = pool;
    S.has_run = false;
    S.other = null;
    driver.wrapper.dispatch.vkCreateBuffer = &S.createBuffer;

    const first = try pool.allocBuffer(.frame, 1);
    const other = S.other orelse try pool.allocBuffer(.frame, 1);
    try testing.expectEqual(first.block, other.block);

    pool.free(first);
    pool.free(other);
    try driver.deinit();
}

test "a failed allocation leaves nothing behind" {
    var driver: fake.Driver = undefined;
    try driver.init();
    const pool = &driver.device.memory_pool;

    for (0..2) |n| {
        fake.fail_after = n;
        try testing.expectError(error.OutOfDeviceMemory, pool.allocBuffer(.frame, 1));
        try testing.expectEqual(0, fake.liveObjects());
    }

    fake.fail_after = null;
    pool.free(try pool.allocBuffer(.frame, 1));
    try driver.deinit();
}

test "buffers aren't in memory that needs a device feature" {
    var driver: fake.Driver = undefined;
    try driver.init();
    const memory = &driver.device.memory;
    memory.memory_type_count = 2;
    const coherent: vk.MemoryPropertyFlags = .{ .host_visible = true, .host_coherent = true };
    memory.memory_types[0] = .{
        .heap_index = 0,
        .property_flags = coherent.merge(.{ .device_coherent_amd = true }),
    };
    memory.memory_types[1] = .{ .heap_index = 0, .property_flags = coherent };

    const pool = &driver.device.memory_pool;
    pool.free(try pool.allocBuffer(.frame, 1));
    try testing.expectEqual(1, fake.last_memory_type);
    try driver.deinit();
}
