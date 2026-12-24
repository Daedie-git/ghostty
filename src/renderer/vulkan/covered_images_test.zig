//! Tests that Kitty images hidden behind others are left out, and only then.
const std = @import("std");
const testing = std.testing;
const terminal = @import("../../terminal/main.zig");
const imagepkg = @import("../image.zig");
const Vulkan = @import("../Vulkan.zig");
const Context = @import("Context.zig");
const fake = @import("fake.zig");

const Fixture = struct {
    driver: fake.Driver,
    api: Vulkan,
    t: terminal.Terminal,
    render_state: terminal.RenderState,
    state: imagepkg.State,

    /// Initializes this in place, because the device has pointers to it.
    fn init(self: *Fixture) !void {
        const alloc = testing.allocator;
        try self.driver.init();
        const ctx: *Context = try .create(alloc, &self.driver.device, null);
        self.api = .{
            .device = &self.driver.device,
            .ctx = ctx,
            .blending = .native,
            .width = 100,
            .height = 100,
        };
        self.t = try .init(testing.io, alloc, .{ .rows = 10, .cols = 10 });
        self.t.width_px = 100;
        self.t.height_px = 100;
        self.render_state = .empty;
        self.state = .empty;
    }

    fn deinit(self: *Fixture) void {
        self.state.deinit(testing.allocator);
        self.render_state.deinit(testing.allocator);
        self.t.deinit(testing.allocator);
        self.api.ctx.destroy();
        self.driver.deinit() catch unreachable;
    }

    /// Run commands of the Kitty graphics protocol, separated by newlines.
    /// Each starts at the top left. `RGB` stands for the data of a red pixel.
    fn run(self: *Fixture, commands: []const u8) void {
        var stream = self.t.vtStream();
        defer stream.deinit();
        var it = std.mem.tokenizeScalar(u8, commands, '\n');
        while (it.next()) |command| {
            stream.nextSlice("\x1b[H\x1b_G");
            const end = std.mem.indexOf(u8, command, "RGB") orelse command.len;
            stream.nextSlice(command[0..end]);
            if (end < command.len) stream.nextSlice("/wAA");
            stream.nextSlice("\x1b\\");
        }
    }

    fn update(self: *Fixture) !void {
        const alloc = testing.allocator;
        try self.render_state.update(alloc, &self.t);
        self.state.kittyUpdate(alloc, &self.t, &self.render_state, &self.api);
    }

    /// Update, and check which images are placed, from the bottom to the top.
    /// Those must be the only ones that are kept.
    fn expect(self: *Fixture, ids: []const u32) !void {
        try self.update();
        try testing.expect(self.state.upload(testing.allocator, &self.api));
        try self.expectPlaced(ids);
        for (ids) |id| try testing.expect(self.image(id).? == .ready);
        var it = self.state.images.keyIterator();
        while (it.next()) |id| {
            try testing.expect(std.mem.indexOfScalar(u32, ids, id.kitty) != null);
        }
    }

    fn expectPlaced(self: *Fixture, ids: []const u32) !void {
        const placements = self.state.kitty_placements.items;
        try testing.expectEqual(ids.len, placements.len);
        for (ids, placements) |id, p| try testing.expectEqual(id, p.image_id.kitty);
    }

    fn image(self: *Fixture, id: u32) ?imagepkg.Image {
        return (self.state.images.get(.{ .kitty = id }) orelse return null).image;
    }
};

test "a hidden image is shown again in the same update" {
    const reveals = [_][]const u8{
        // Deleted, with and without its data.
        "a=d,d=i,i=2",
        "a=d,d=I,i=2",
        // Replaced by an image with alpha.
        "a=T,i=2,p=1,f=32,s=1,v=1,c=2,r=2,C=1;/wAA/w==",
        // Made smaller, and moved within its cell.
        "a=p,i=2,p=1,c=1,r=2,C=1",
        "a=p,i=2,p=1,c=2,r=2,X=1,C=1",
        // Put behind the other one.
        "a=p,i=2,p=1,c=2,r=2,z=-1,C=1",
    };
    for (reveals, 0..) |reveal, i| {
        errdefer std.debug.print("case {}\n", .{i});
        var f: Fixture = undefined;
        try f.init();
        defer f.deinit();
        f.run(
            \\a=T,i=1,p=1,f=24,s=1,v=1,c=2,r=2,C=1;RGB
            \\a=T,i=2,p=1,f=24,s=1,v=1,c=2,r=2,C=1;RGB
        );
        try f.expect(&.{2});

        f.run(reveal);
        try f.update();
        try testing.expect(f.state.upload(testing.allocator, &f.api));
        try testing.expect((f.image(1) orelse return error.StillHidden) == .ready);
        if (i == reveals.len - 1) {
            // Now the other one hides it.
            try f.expectPlaced(&.{1});
        } else {
            try testing.expectEqual(1, f.state.kitty_placements.items[0].image_id.kitty);
        }
    }
}

test "a hidden image is shown again when the other one moves away" {
    var f: Fixture = undefined;
    try f.init();
    defer f.deinit();
    f.run(
        \\a=T,i=1,p=1,f=24,s=1,v=1,c=2,r=2,C=1;RGB
        \\a=T,i=2,p=1,f=24,s=1,v=1,c=2,r=2,C=1;RGB
    );
    try f.expect(&.{2});

    var stream = f.t.vtStream();
    defer stream.deinit();
    // They scroll together.
    stream.nextSlice("\x1b[10H\n");
    try f.expect(&.{2});
    stream.nextSlice("\x1b[5;5H\x1b_Ga=p,i=2,p=1,c=2,r=2,C=1\x1b\\");
    try f.expect(&.{ 1, 2 });
}

test "only certainly hidden images are left out" {
    const cases = [_]struct { commands: []const u8, ids: []const u32 }{
        // A video without image IDs or placement IDs is like this.
        .{ .commands =
        \\a=T,i=1,f=24,s=1,v=1,C=1;RGB
        \\a=T,i=2,f=24,s=1,v=1,C=1;RGB
        \\a=T,i=3,f=24,s=1,v=1,C=1;RGB
        \\a=T,i=4,f=24,s=1,v=1,C=1;RGB
        , .ids = &.{4} },
        // At the same z-index the ID decides, not the time.
        .{ .commands =
        \\a=T,i=2,f=24,s=1,v=1,C=1;RGB
        \\a=T,i=1,f=24,s=1,v=1,C=1;RGB
        , .ids = &.{2} },
        // The z-index comes first, also in other layers.
        .{ .commands =
        \\a=T,i=1,f=24,s=1,v=1,z=2,C=1;RGB
        \\a=T,i=2,f=24,s=1,v=1,z=1,C=1;RGB
        \\a=T,i=3,f=24,s=1,v=1,z=-1,C=1;RGB
        \\a=T,i=4,f=24,s=1,v=1,z=-1500000000,C=1;RGB
        , .ids = &.{1} },
        // Alpha, even if every pixel is opaque.
        .{ .commands =
        \\a=T,i=1,f=24,s=1,v=1,C=1;RGB
        \\a=T,i=2,f=32,s=1,v=1,C=1;/wAA/w==
        , .ids = &.{ 1, 2 } },
        // But an image with alpha can be hidden.
        .{ .commands =
        \\a=T,i=1,f=32,s=1,v=1,C=1;/wAA/w==
        \\a=T,i=2,f=24,s=1,v=1,C=1;RGB
        , .ids = &.{2} },
        // It can be hidden by one that isn't right above it.
        .{ .commands =
        \\a=T,i=1,f=24,s=1,v=1,c=2,r=2,C=1;RGB
        \\a=T,i=2,f=24,s=1,v=1,c=3,r=1,C=1;RGB
        \\a=T,i=3,f=24,s=1,v=1,c=2,r=3,C=1;RGB
        , .ids = &.{ 2, 3 } },
        // A larger one below hides more than the one above.
        .{ .commands =
        \\a=T,i=1,f=24,s=1,v=1,c=2,r=2,C=1;RGB
        \\a=T,i=2,f=24,s=1,v=1,c=3,r=3,C=1;RGB
        \\a=T,i=3,f=24,s=1,v=1,c=1,r=1,C=1;RGB
        , .ids = &.{ 2, 3 } },
        // Partial overlap in either direction. Together they'd hide it, but
        // we don't look for that.
        .{ .commands =
        \\a=T,i=1,f=24,s=1,v=1,c=2,r=2,C=1;RGB
        \\a=T,i=2,f=24,s=1,v=1,c=1,r=2,C=1;RGB
        \\a=T,i=3,f=24,s=1,v=1,c=2,r=1,C=1;RGB
        , .ids = &.{ 1, 2, 3 } },
        // An offset leaves the start of the lower one visible, or its end.
        .{ .commands =
        \\a=T,i=1,f=24,s=1,v=1,c=1,r=1,C=1;RGB
        \\a=T,i=2,f=24,s=1,v=1,c=2,r=2,Y=1,C=1;RGB
        , .ids = &.{ 1, 2 } },
        .{ .commands =
        \\a=T,i=1,f=24,s=1,v=1,X=1,C=1;RGB
        \\a=T,i=2,f=24,s=1,v=1,C=1;RGB
        , .ids = &.{ 1, 2 } },
        // But not here.
        .{ .commands =
        \\a=T,i=1,f=24,s=1,v=1,X=1,Y=1,C=1;RGB
        \\a=T,i=2,f=24,s=1,v=1,c=1,r=1,C=1;RGB
        , .ids = &.{2} },
        // An image that was animated has alpha, also in its first frame.
        .{ .commands =
        \\a=T,i=1,f=24,s=1,v=1,C=1;RGB
        \\a=T,i=2,f=24,s=1,v=1,C=1;RGB
        \\a=f,i=2,f=24,s=1,v=1;RGB
        , .ids = &.{ 1, 2 } },
        .{ .commands =
        \\a=T,i=1,f=24,s=1,v=1,C=1;RGB
        \\a=T,i=2,f=24,s=1,v=1,C=1;RGB
        \\a=f,i=2,f=24,s=1,v=1;RGB
        \\a=a,i=2,c=2
        , .ids = &.{ 1, 2 } },
        // A hidden animation.
        .{ .commands =
        \\a=T,i=1,f=24,s=1,v=1,C=1;RGB
        \\a=f,i=1,f=24,s=1,v=1;RGB
        \\a=a,i=1,c=2
        \\a=T,i=2,f=24,s=1,v=1,C=1;RGB
        , .ids = &.{2} },
        // Two placements of the same image, where one hides the other.
        .{ .commands =
        \\a=T,i=1,p=1,f=24,s=1,v=1,C=1;RGB
        \\a=p,i=1,p=2,z=1,C=1
        , .ids = &.{1} },
    };
    for (cases, 0..) |case, i| {
        errdefer std.debug.print("case {}\n", .{i});
        var f: Fixture = undefined;
        try f.init();
        defer f.deinit();
        f.run(case.commands);
        try f.expect(case.ids);
        // Nothing changes when everything is there already.
        try f.expect(case.ids);

        const placements = f.state.kitty_placements.items;
        for (placements, 0..) |p, j| {
            const layer: terminal.RenderState.ImageLayer = if (j < f.state.kitty_bg_end)
                .below_background
            else if (j < f.state.kitty_text_end)
                .below_text
            else
                .above_text;
            try testing.expectEqual(layer, p.layer);
        }
    }
}

test "an image with a hidden and a visible placement is kept" {
    // The visible one is above or below the image that hides the other one.
    for ([_]i32{ -1, 1 }) |z| {
        var f: Fixture = undefined;
        try f.init();
        defer f.deinit();
        f.run(
            \\a=T,i=1,p=1,f=24,s=1,v=1,z=-2,C=1;RGB
            \\a=T,i=2,p=1,f=24,s=1,v=1,C=1;RGB
        );
        try f.expect(&.{2});
        var buf: [64]u8 = undefined;
        var stream = f.t.vtStream();
        defer stream.deinit();
        stream.nextSlice(try std.fmt.bufPrint(
            &buf,
            "\x1b[5;5H\x1b_Ga=p,i=1,p=2,z={},C=1\x1b\\",
            .{z},
        ));
        const ids: []const u32 = if (z < 0) &.{ 1, 2 } else &.{ 2, 1 };
        try f.expect(ids);
        const texture = f.image(1).?.ready.image;

        // The texture stays the same.
        f.run("a=p,i=2,p=1,c=2,r=2,C=1");
        try f.expect(ids);
        try testing.expectEqual(texture, f.image(1).?.ready.image);
    }
}

test "an image that can't be uploaded doesn't hide anything" {
    var f: Fixture = undefined;
    try f.init();
    defer f.deinit();
    f.run(
        \\a=T,i=1,f=24,s=1,v=1,C=1;RGB
        \\a=T,i=2,f=24,s=2,v=1,c=1,r=1,C=1;/wAA/wAA
    );

    // It's too large for the device.
    f.driver.device.max_image_size = 1;
    try f.update();
    try f.expectPlaced(&.{ 1, 2 });
    try testing.expect(!f.state.upload(testing.allocator, &f.api));
    try testing.expect(f.image(1).? == .ready);
    try testing.expect(f.image(2).? == .pending);
    f.driver.device.max_image_size = 1000;

    // There's no memory.
    fake.fail_after = 0;
    try f.update();
    try f.expectPlaced(&.{ 1, 2 });
    fake.fail_after = null;
    try f.expect(&.{2});

    // The same when it has an older texture.
    f.run("a=T,i=2,f=24,s=1,v=1,c=1,r=1,C=1;RGB");
    fake.fail_after = 0;
    try f.update();
    try f.expectPlaced(&.{ 1, 2 });
    try testing.expect(f.image(2).? == .replace);
    fake.fail_after = null;
    try f.expect(&.{2});
}

test "an image that isn't there yet doesn't hide anything" {
    const alloc = testing.allocator;
    var f: Fixture = undefined;
    try f.init();
    defer f.deinit();
    f.run(
        \\a=T,i=1,p=1,f=24,s=1,v=1,c=1,r=1,C=1;RGB
        \\a=T,i=2,p=1,f=24,s=1,v=1,c=1,r=1,C=1;RGB
    );
    try f.expect(&.{2});

    // The parts of a new version don't change what is there.
    f.run("a=t,i=2,f=24,s=1,v=1,m=1;/wAA");
    try f.expect(&.{2});
    f.run("m=0;");

    // The embedder still has to decode this one.
    const screen = f.t.screens.active;
    const storage = &screen.kitty_images;
    const pending = try storage.addPendingImage(testing.io, alloc, screen, .{
        .id = 2,
        .width = 1,
        .height = 1,
        .format = .rgb,
        .data = .{ .pending = 3 },
    });
    f.run("a=p,i=2,p=1,c=1,r=1,C=1");
    try f.expect(&.{1});
    try testing.expect(pending.complete(storage, testing.io, try alloc.dupe(u8, "rgb")));
    try f.expect(&.{2});
}

test "an image that can't be prepared doesn't hide anything" {
    const alloc = testing.allocator;
    for (0..100) |fail_index| {
        errdefer std.debug.print("fail_index {}\n", .{fail_index});
        var f: Fixture = undefined;
        try f.init();
        defer f.deinit();
        f.run("a=T,i=1,f=24,s=1,v=1,c=1,r=1,C=1;RGB");
        try f.expect(&.{1});

        f.run("a=T,i=2,f=24,s=1,v=1,c=1,r=1,C=1;RGB");
        try f.render_state.update(alloc, &f.t);
        try f.state.kitty_placements.ensureTotalCapacity(alloc, 2);
        var failing: testing.FailingAllocator = .init(alloc, .{ .fail_index = fail_index });
        f.state.kittyUpdate(failing.allocator(), &f.t, &f.render_state, &f.api);
        if (!failing.has_induced_failure) {
            try testing.expect(fail_index >= 2);
            try f.expectPlaced(&.{2});
            return;
        }

        // Without memory for the image, or only without memory to look for
        // hidden ones.
        const ids: []const u32 = if (f.image(2) == null) &.{1} else &.{ 1, 2 };
        try f.expectPlaced(ids);
        try testing.expect(f.state.upload(alloc, &f.api));
        try testing.expect(f.image(1).? == .ready);
    }
    return error.TestUnexpectedResult;
}

test "images that were replaced don't pile up while nothing can be drawn" {
    var f: Fixture = undefined;
    try f.init();
    defer f.deinit();
    f.run("a=T,i=1,f=24,s=1,v=1,C=1;RGB");
    try f.update();
    const resources = f.api.ctx.resources;
    var buf: [64]u8 = undefined;
    for (2..50) |id| {
        f.run(try std.fmt.bufPrint(&buf, "a=T,i={},f=24,s=1,v=1,C=1;RGB", .{id}));
        try f.update();
        try f.expectPlaced(&.{@intCast(id)});
        try testing.expectEqual(1, f.state.images.count());
        // The texture and its staging memory.
        try testing.expectEqual(resources + 2, f.api.ctx.resources);
    }
}

test "an image that can't be prepared when it's revealed is prepared later" {
    const alloc = testing.allocator;
    for (0..100) |fail_index| {
        errdefer std.debug.print("fail_index {}\n", .{fail_index});
        var f: Fixture = undefined;
        try f.init();
        defer f.deinit();
        f.run(
            \\a=T,i=1,f=24,s=1,v=1,C=1;RGB
            \\a=T,i=2,f=24,s=1,v=1,C=1;RGB
        );
        try f.expect(&.{2});
        f.run("a=d,d=I,i=2");
        try f.render_state.update(alloc, &f.t);
        // Adding the placement can fail too.
        f.state.kitty_placements.clearAndFree(alloc);
        var failing: testing.FailingAllocator = .init(alloc, .{ .fail_index = fail_index });
        f.state.kittyUpdate(failing.allocator(), &f.t, &f.render_state, &f.api);

        const placed = f.state.kitty_placements.items.len == 1;
        try testing.expectEqual(!placed, f.state.kittyRequiresUpdate(&f.t, &f.render_state));
        if (!failing.has_induced_failure) {
            try testing.expect(fail_index >= 2 and placed);
            return;
        }
        // The next update is like any other. Nothing in the terminal changed.
        try f.render_state.update(alloc, &f.t);
        if (f.state.kittyRequiresUpdate(&f.t, &f.render_state)) try f.update();
        try f.expectPlaced(&.{1});
        try testing.expect(!f.state.kittyRequiresUpdate(&f.t, &f.render_state));
        try testing.expect(f.state.upload(alloc, &f.api));
        try testing.expect(f.image(1).? == .ready);
    }
    return error.TestUnexpectedResult;
}
