//! Wrapper for handling samplers.
const Self = @This();

const vk = @import("vulkan");
const Device = @import("Device.zig");

/// Options for initializing a sampler.
pub const Options = struct {
    device: *const Device,
    min_filter: vk.Filter,
    mag_filter: vk.Filter,
    address_mode_u: vk.SamplerAddressMode,
    address_mode_v: vk.SamplerAddressMode,
};

sampler: vk.Sampler,
device: *const Device,

/// Initialize a sampler
pub fn init(opts: Options) !Self {
    return .{
        .device = opts.device,
        .sampler = try opts.device.vkd.createSampler(&.{
            .min_filter = opts.min_filter,
            .mag_filter = opts.mag_filter,
            // Our textures don't have mipmaps.
            .mipmap_mode = .nearest,
            .address_mode_u = opts.address_mode_u,
            .address_mode_v = opts.address_mode_v,
            .address_mode_w = .clamp_to_edge,
            .mip_lod_bias = 0,
            .anisotropy_enable = .false,
            .max_anisotropy = 1,
            .compare_enable = .false,
            .compare_op = .never,
            .min_lod = 0,
            .max_lod = 0,
            .border_color = .float_transparent_black,
            .unnormalized_coordinates = .false,
        }, null),
    };
}

/// No frame that uses the sampler may be in flight.
pub fn deinit(self: Self) void {
    self.device.vkd.destroySampler(self.sampler, null);
}
