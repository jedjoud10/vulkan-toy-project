use lye::vk;

pub struct Samplers {
    pub linear_unclamped: vk::Sampler,
    pub linear_clamped: vk::Sampler,
    pub nearest: vk::Sampler,
}

// TODO: these should be settings that are passed as arguments. not constants
const MIP_LOD_BIAS: f32 = 0f32;
const ENABLE_ANISOTROPY: bool = false; // 16x anisotropy causes a massive perf-hit on my HW. expected tbh 
const MAX_ANISOTROPY: f32 = 16f32;

impl Samplers {
    pub unsafe fn create_samplers(device: &lye::Device) -> Self {
        let linear_unclamped_create_info = vk::SamplerCreateInfo::default()
            .address_mode_u(vk::SamplerAddressMode::REPEAT)
            .address_mode_v(vk::SamplerAddressMode::REPEAT)
            .address_mode_w(vk::SamplerAddressMode::REPEAT)
            .min_filter(vk::Filter::CUBIC_IMG)
            .mag_filter(vk::Filter::LINEAR)
            .mipmap_mode(vk::SamplerMipmapMode::LINEAR)
            .mip_lod_bias(MIP_LOD_BIAS)
            .max_anisotropy(MAX_ANISOTROPY)
            .anisotropy_enable(ENABLE_ANISOTROPY)
            .max_lod(100f32)
            .min_lod(0f32);
        let linear_unclamped = device.create_sampler(&linear_unclamped_create_info, None).unwrap();

        let linear_clamped_create_info = vk::SamplerCreateInfo::default()
            .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .min_filter(vk::Filter::LINEAR)
            .mag_filter(vk::Filter::LINEAR)
            .mipmap_mode(vk::SamplerMipmapMode::LINEAR)
            .mip_lod_bias(MIP_LOD_BIAS)
            .max_lod(100f32)
            .min_lod(0f32);
        let linear_clamped = device.create_sampler(&linear_clamped_create_info, None).unwrap();

        let nearest_create_info = vk::SamplerCreateInfo::default()
            .address_mode_u(vk::SamplerAddressMode::REPEAT)
            .address_mode_v(vk::SamplerAddressMode::REPEAT)
            .address_mode_w(vk::SamplerAddressMode::REPEAT)
            .mag_filter(vk::Filter::NEAREST)
            .min_filter(vk::Filter::NEAREST)
            .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
            .mip_lod_bias(MIP_LOD_BIAS)
            .max_lod(100f32)
            .min_lod(0f32);

        let nearest = device.create_sampler(&nearest_create_info, None).unwrap();

        Self {
            linear_unclamped,
            linear_clamped,
            nearest,
        }
    }

    pub unsafe fn destroy_samplers(self, device: &lye::Device) {
        device.destroy_sampler(self.linear_unclamped, None);
        device.destroy_sampler(self.linear_clamped, None);
        device.destroy_sampler(self.nearest, None);
    }
}