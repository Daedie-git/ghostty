//! Wrapper for handling render passes.
const Self = @This();

const std = @import("std");
const vk = @import("vulkan");
const Context = @import("Context.zig");
const Pipeline = @import("Pipeline.zig");
const Sampler = @import("Sampler.zig");
const Target = @import("Target.zig");
const Texture = @import("Texture.zig");
const Binding = @import("shaders.zig").Binding;

const log = std.log.scoped(.vulkan);

/// Options for beginning a render pass.
pub const Options = struct {
    /// Color attachments for this render pass.
    attachments: []const Attachment,

    recording: *Context.Recording,

    /// Describes a color attachment.
    pub const Attachment = struct {
        target: union(enum) {
            texture: Texture,
            target: Target,
        },
        clear_color: ?[4]f32 = null,
    };
};

/// How the vertices of a step form triangles.
pub const Primitive = enum {
    triangle,
    triangle_strip,

    fn toVk(self: Primitive) vk.PrimitiveTopology {
        return switch (self) {
            .triangle => .triangle_list,
            .triangle_strip => .triangle_strip,
        };
    }
};

/// Describes a step in a render pass.
pub const Step = struct {
    pipeline: Pipeline,
    uniforms: ?vk.Buffer = null,
    buffers: []const ?vk.Buffer = &.{},
    textures: []const ?Texture = &.{},
    samplers: []const ?Sampler = &.{},
    draw: Draw,

    /// Describes the draw call for this step.
    pub const Draw = struct {
        type: Primitive,
        vertex_count: usize,
        instance_count: usize = 1,
    };
};

recording: *Context.Recording,

/// Begin a render pass.
pub fn begin(opts: Options) Self {
    const self: Self = .{ .recording = opts.recording };
    const recording = self.recording;
    if (recording.unsupported) return self;

    const attachment = opts.attachments[0];
    const view = switch (attachment.target) {
        .target => |target| recording.view(target.format),
        .texture => {
            self.unsupported("custom shaders");
            return self;
        },
    };

    const area: vk.Rect2D = .{
        .offset = .{ .x = 0, .y = 0 },
        .extent = .{ .width = recording.width, .height = recording.height },
    };
    recording.cmd.beginRendering(&.{
        .render_area = area,
        .layer_count = 1,
        .view_mask = 0,
        .color_attachment_count = 1,
        .p_color_attachments = &.{.{
            .image_view = view,
            .image_layout = .color_attachment_optimal,
            .resolve_mode = .{},
            .resolve_image_layout = .undefined,
            .load_op = if (attachment.clear_color != null) .clear else .load,
            .store_op = .store,
            .clear_value = .{ .color = .{
                .float_32 = attachment.clear_color orelse @splat(0),
            } },
        }},
    });

    // Our shaders use clip space with +Y = up, as in OpenGL and Metal. In
    // Vulkan that takes a viewport that starts at the bottom.
    const height: f32 = @floatFromInt(recording.height);
    recording.cmd.setViewport(0, &.{.{
        .x = 0,
        .y = height,
        .width = @floatFromInt(recording.width),
        .height = -height,
        .min_depth = 0,
        .max_depth = 1,
    }});
    recording.cmd.setScissor(0, &.{area});

    return self;
}

/// Add a step to this render pass.
pub fn step(self: *Self, s: Step) void {
    if (s.draw.instance_count == 0) return;
    if (self.recording.unsupported) return;

    if (s.pipeline.pipeline == .null) return self.unsupported("text and images");

    // Bind the uniforms, and all buffers but the first, which is for
    // vertices. Pushed descriptors are part of the command buffer, so there
    // is nothing to allocate or to keep for each step.
    const cmd = self.recording.cmd;
    const storage = if (s.buffers.len > 1) s.buffers[1] else null;
    for ([_]struct { Binding, vk.DescriptorType, ?vk.Buffer }{
        .{ .uniforms, .uniform_buffer, s.uniforms },
        .{ .bg_cells, .storage_buffer, storage },
    }) |entry| {
        const binding, const descriptor_type, const buffer = entry;
        cmd.pushDescriptorSetKHR(.graphics, s.pipeline.layout, 0, &.{.{
            .dst_set = .null,
            .dst_binding = @backingInt(binding),
            .dst_array_element = 0,
            .descriptor_count = 1,
            .descriptor_type = descriptor_type,
            .p_buffer_info = &.{.{
                .buffer = buffer orelse continue,
                .offset = 0,
                .range = vk.WHOLE_SIZE,
            }},
        }});
    }

    cmd.bindPipeline(.graphics, s.pipeline.pipeline);
    cmd.setPrimitiveTopology(s.draw.type.toVk());
    cmd.draw(
        @intCast(s.draw.vertex_count),
        @intCast(s.draw.instance_count),
        0,
        0,
    );
}

/// Complete this render pass.
/// This struct can no longer be used after calling this.
pub fn complete(self: *const Self) void {
    if (self.recording.unsupported) return;
    self.recording.cmd.endRendering();
}

/// Give up on the frame because we can't draw a part of it. A frame that
/// isn't complete must not be presented.
fn unsupported(self: *const Self, what: []const u8) void {
    if (!self.recording.unsupported) {
        log.warn("frame not drawn, the Vulkan renderer doesn't support {s} yet", .{what});
    }
    self.recording.unsupported = true;
}
