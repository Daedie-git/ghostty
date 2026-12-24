//! Wrapper for handling render passes.
const Self = @This();

const std = @import("std");
const vk = @import("vulkan");
const Context = @import("Context.zig");
const Pipeline = @import("Pipeline.zig");
const Sampler = @import("Sampler.zig");
const Target = @import("Target.zig");
const Texture = @import("Texture.zig");
const Slice = @import("buffer.zig").Slice;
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
    uniforms: ?Slice = null,
    buffers: []const ?Slice = &.{},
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

    // Bind everything that the shaders use. The first buffer is for vertices.
    // Pushed descriptors are part of the command buffer, so there is nothing
    // to allocate or to keep for each step.
    const cmd = self.recording.cmd;
    var descriptors: Descriptors = .{};
    if (s.uniforms) |v| descriptors.addBuffer(.uniforms, v);
    if (s.buffers.len > 1) if (s.buffers[1]) |v| descriptors.addBuffer(.bg_cells, v);
    for (s.textures, 0..) |texture, i| descriptors.addTexture(
        s.pipeline.textures[i],
        texture orelse continue,
        self.recording.ctx.device.sampler,
    );
    cmd.pushDescriptorSetKHR(
        .graphics,
        s.pipeline.layout,
        0,
        descriptors.writes[0..descriptors.len],
    );
    if (s.buffers.len > 0) if (s.buffers[0]) |v| {
        cmd.bindVertexBuffers(0, &.{v.buffer}, &.{v.offset});
    };

    cmd.bindPipeline(.graphics, s.pipeline.pipeline);
    cmd.setPrimitiveTopology(s.draw.type.toVk());
    cmd.draw(
        @intCast(s.draw.vertex_count),
        @intCast(s.draw.instance_count),
        0,
        0,
    );
}

/// The descriptors of a step. This has pointers to itself, so it must stay
/// where it is.
const Descriptors = struct {
    const max = std.enums.values(Binding).len;

    writes: [max]vk.WriteDescriptorSet = undefined,
    buffers: [max]vk.DescriptorBufferInfo = undefined,
    images: [max]vk.DescriptorImageInfo = undefined,
    len: usize = 0,

    fn addBuffer(self: *Descriptors, binding: Binding, slice: Slice) void {
        const info = &self.buffers[self.len];
        info.* = .{ .buffer = slice.buffer, .offset = slice.offset, .range = slice.size };
        self.add(binding).p_buffer_info = info[0..1];
    }

    fn addTexture(self: *Descriptors, binding: Binding, texture: Texture, sampler: Sampler) void {
        const info = &self.images[self.len];
        info.* = .{
            .sampler = sampler.sampler,
            .image_view = texture.view,
            .image_layout = .shader_read_only_optimal,
        };
        self.add(binding).p_image_info = info[0..1];
    }

    fn add(self: *Descriptors, binding: Binding) *vk.WriteDescriptorSet {
        const write = &self.writes[self.len];
        self.len += 1;
        write.* = .{
            .dst_set = .null,
            .dst_binding = @backingInt(binding),
            .dst_array_element = 0,
            .descriptor_count = 1,
            .descriptor_type = binding.descriptorType(),
        };
        return write;
    }
};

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
