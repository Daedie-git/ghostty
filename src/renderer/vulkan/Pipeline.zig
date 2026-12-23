//! Wrapper for handling render pipelines.
const Self = @This();

const std = @import("std");
const vk = @import("vulkan");
const Binding = @import("shaders.zig").Binding;

/// Options for initializing a render pipeline.
pub const Options = struct {
    vkd: vk.DeviceProxy,

    /// The layout from `initLayout`.
    layout: vk.PipelineLayout,

    /// The module with both functions
    module: vk.ShaderModule,
    /// Name of the vertex function
    vertex_fn: [:0]const u8,
    /// Name of the fragment function
    fragment_fn: [:0]const u8,

    /// The format of the images that this draws to.
    format: vk.Format,

    /// Whether to enable blending.
    blending_enabled: bool = true,
};

/// This is null for pipelines that aren't implemented yet. A frame that uses
/// one fails.
pipeline: vk.Pipeline,
layout: vk.PipelineLayout,

pub const unimplemented: Self = .{ .pipeline = .null, .layout = .null };

/// Create the layout that all pipelines share. Every resource has its own
/// binding, so what a pipeline doesn't use can simply be left out.
pub fn initLayout(vkd: vk.DeviceProxy) !struct { vk.DescriptorSetLayout, vk.PipelineLayout } {
    var bindings: [std.enums.values(Binding).len]vk.DescriptorSetLayoutBinding = undefined;
    for (std.enums.values(Binding), &bindings) |binding, *desc| desc.* = .{
        .binding = @backingInt(binding),
        .descriptor_type = switch (binding) {
            .uniforms => .uniform_buffer,
            .bg_cells => .storage_buffer,
            .image_texture,
            .atlas_grayscale,
            .atlas_color,
            => .combined_image_sampler,
        },
        .descriptor_count = 1,
        .stage_flags = .{ .vertex = true, .fragment = true },
    };

    const set_layout = try vkd.createDescriptorSetLayout(&.{
        .flags = .{ .push_descriptor = true },
        .binding_count = bindings.len,
        .p_bindings = &bindings,
    }, null);
    errdefer vkd.destroyDescriptorSetLayout(set_layout, null);

    return .{ set_layout, try vkd.createPipelineLayout(&.{
        .set_layout_count = 1,
        .p_set_layouts = &.{set_layout},
    }, null) };
}

pub fn init(opts: Options) !Self {
    const stages = [_]vk.PipelineShaderStageCreateInfo{
        .{
            .stage = .{ .vertex = true },
            .module = opts.module,
            .p_name = opts.vertex_fn,
        },
        .{
            .stage = .{ .fragment = true },
            .module = opts.module,
            .p_name = opts.fragment_fn,
        },
    };
    const dynamic_states = [_]vk.DynamicState{ .viewport, .scissor, .primitive_topology };

    var pipeline: [1]vk.Pipeline = undefined;
    _ = try opts.vkd.createGraphicsPipelines(.null, &.{.{
        .p_next = &vk.PipelineRenderingCreateInfo{
            .view_mask = 0,
            .color_attachment_count = 1,
            .p_color_attachment_formats = &.{opts.format},
            .depth_attachment_format = .undefined,
            .stencil_attachment_format = .undefined,
        },
        .stage_count = stages.len,
        .p_stages = &stages,
        .p_vertex_input_state = &.{},
        .p_input_assembly_state = &.{
            // The draw sets the actual one.
            .topology = .triangle_list,
            .primitive_restart_enable = .false,
        },
        .p_viewport_state = &.{ .viewport_count = 1, .scissor_count = 1 },
        .p_rasterization_state = &.{
            .depth_clamp_enable = .false,
            .rasterizer_discard_enable = .false,
            .polygon_mode = .fill,
            .front_face = .counter_clockwise,
            .depth_bias_enable = .false,
            .depth_bias_constant_factor = 0,
            .depth_bias_clamp = 0,
            .depth_bias_slope_factor = 0,
            .line_width = 1,
        },
        .p_multisample_state = &.{
            .rasterization_samples = .{ .@"1" = true },
            .sample_shading_enable = .false,
            .min_sample_shading = 0,
            .alpha_to_coverage_enable = .false,
            .alpha_to_one_enable = .false,
        },
        .p_color_blend_state = &.{
            .logic_op_enable = .false,
            .logic_op = .copy,
            .attachment_count = 1,
            .p_attachments = &.{.{
                // All our colors have premultiplied alpha.
                .blend_enable = .fromBool(opts.blending_enabled),
                .src_color_blend_factor = .one,
                .dst_color_blend_factor = .one_minus_src_alpha,
                .color_blend_op = .add,
                .src_alpha_blend_factor = .one,
                .dst_alpha_blend_factor = .one_minus_src_alpha,
                .alpha_blend_op = .add,
                .color_write_mask = .{ .r = true, .g = true, .b = true, .a = true },
            }},
            .blend_constants = @splat(0),
        },
        .p_dynamic_state = &.{
            .dynamic_state_count = dynamic_states.len,
            .p_dynamic_states = &dynamic_states,
        },
        .layout = opts.layout,
        .subpass = 0,
        .base_pipeline_index = -1,
    }}, null, &pipeline);

    return .{ .pipeline = pipeline[0], .layout = opts.layout };
}

pub fn deinit(self: *const Self, vkd: vk.DeviceProxy) void {
    // Destroying null does nothing.
    vkd.destroyPipeline(self.pipeline, null);
}
