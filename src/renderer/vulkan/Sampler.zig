//! Wrapper for handling samplers.
//!
//! Only custom shaders use these, and they aren't implemented yet.
const Self = @This();

/// Options for initializing a sampler.
pub const Options = struct {};

/// Initialize a sampler
pub fn init(_: Options) error{}!Self {
    return .{};
}

pub fn deinit(_: Self) void {}
