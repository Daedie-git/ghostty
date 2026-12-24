//! Wrapper for handling render pipelines.
const Self = @This();

const std = @import("std");
const vk = @import("vulkan");
const Binding = @import("shaders.zig").Binding;

/// Options for initializing a render pipeline.
///
/// If `VertexAttributes` is given to `init`, each instance gets one of them
/// from the first buffer of the step.
pub const Options = struct {
    vkd: vk.DeviceProxy,

    /// The layout from `initLayout`.
    layout: vk.PipelineLayout,

    vertex_module: vk.ShaderModule,
    fragment_module: vk.ShaderModule,
    /// Name of the vertex function
    vertex_fn: [:0]const u8,
    /// Name of the fragment function
    fragment_fn: [:0]const u8,

    /// The format of the images that this draws to.
    format: vk.Format,

    /// The bindings for the textures of a step, in the same order.
    textures: []const Binding = &.{},

    /// Whether to enable blending.
    blending_enabled: bool = true,
};

pipeline: vk.Pipeline,
layout: vk.PipelineLayout,
textures: []const Binding,

/// Create the layout that all pipelines share. Every resource has its own
/// binding, so what a pipeline doesn't use can simply be left out.
pub fn initLayout(vkd: vk.DeviceProxy) !struct { vk.DescriptorSetLayout, vk.PipelineLayout } {
    var bindings: [std.enums.values(Binding).len]vk.DescriptorSetLayoutBinding = undefined;
    for (std.enums.values(Binding), &bindings) |binding, *desc| desc.* = .{
        .binding = @backingInt(binding),
        .descriptor_type = binding.descriptorType(),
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

pub fn init(comptime VertexAttributes: ?type, opts: Options) !Self {
    const stages = [_]vk.PipelineShaderStageCreateInfo{
        .{
            .stage = .{ .vertex = true },
            .module = opts.vertex_module,
            .p_name = opts.vertex_fn,
        },
        .{
            .stage = .{ .fragment = true },
            .module = opts.fragment_module,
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
        .p_vertex_input_state = if (VertexAttributes) |T| &.{
            .vertex_binding_description_count = 1,
            .p_vertex_binding_descriptions = &.{.{
                .binding = 0,
                .stride = @sizeOf(T),
                .input_rate = .instance,
            }},
            .vertex_attribute_description_count = (comptime vertexAttributes(T)).len,
            .p_vertex_attribute_descriptions = &comptime vertexAttributes(T),
        } else &.{},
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

    return .{ .pipeline = pipeline[0], .layout = opts.layout, .textures = opts.textures };
}

pub fn deinit(self: *const Self, vkd: vk.DeviceProxy) void {
    vkd.destroyPipeline(self.pipeline, null);
}

/// The fields of the struct in order, which is how Slang assigns locations.
fn vertexAttributes(
    comptime T: type,
) [@typeInfo(T).@"struct".field_names.len]vk.VertexInputAttributeDescription {
    const info = @typeInfo(T).@"struct";
    var result: [info.field_names.len]vk.VertexInputAttributeDescription = undefined;
    for (info.field_names, info.field_types, 0..) |name, Field, i| result[i] = .{
        .location = i,
        .binding = 0,
        .format = vertexFormat(Field),
        .offset = @offsetOf(T, name),
    };
    return result;
}

fn vertexFormat(comptime T: type) vk.Format {
    return switch (T) {
        f32 => .r32_sfloat,
        [2]f32 => .r32g32_sfloat,
        [4]f32 => .r32g32b32a32_sfloat,
        [2]u32 => .r32g32_uint,
        [2]u16 => .r16g16_uint,
        [2]i16 => .r16g16_sint,
        [4]u8 => .r8g8b8a8_uint,
        u8 => .r8_uint,
        else => switch (@typeInfo(T)) {
            .@"enum" => |v| vertexFormat(v.tag_type),
            .@"struct" => |v| vertexFormat(v.backing_integer.?),
            else => @compileError("unsupported vertex attribute: " ++ @typeName(T)),
        },
    };
}
