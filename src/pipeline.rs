use std::{collections::{HashMap, HashSet}, ffi::CString, ops::{Deref, Index}, str::FromStr};

use lye::{TaggedStructure, vk};
use bytemuck::{Pod, Zeroable};
use rayon::iter::{IntoParallelIterator, ParallelIterator};
use smallvec::SmallVec;

pub type GraphicsPipelines = HashMap<&'static str, GenericGraphicsPipeline>;
pub type ComputePipelines = HashMap<&'static str, GenericComputePipeline>;

// TODO: redesign this so that it is better aligned to memory
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct PerFrameUniformData {
    pub view_matrix: vek::Mat4<f32>,
    pub projection_matrix: vek::Mat4<f32>,
    pub inv_view_matrix: vek::Mat4<f32>,
    pub inv_projection_matrix: vek::Mat4<f32>,
    pub view_projection_matrix: vek::Mat4<f32>,
    pub screen_resolution: vek::Vec2<f32>,
    pub _padding: vek::Vec2<f32>,
    pub position: vek::Vec4<f32>,
    pub forward: vek::Vec4<f32>,
    pub sun: vek::Vec4<f32>,
    pub camera_frustum_planes: [vek::Vec4<f32>; 6],
    pub debug_type: u32,
    pub toggles_bitmask: u32,
    pub time: f32,
    pub _padding2: u32,
    pub frame_count: u64,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct PostProcessPushConstants {
    pub bloom_sampled_images_entire_bloom_image_view_start: u32,
}

pub struct SingleEntryPointWrapper {
    pub pipeline: vk::Pipeline,
    pub debug_pipeline_name: &'static str,
}

pub enum GenericPipeline {
    Graphics(GenericGraphicsPipeline),
    Compute(GenericComputePipeline),
}

pub struct GenericGraphicsPipeline {
    pub debug_pipeline_name: &'static str,
    pub module: vk::ShaderModule,
    pub pipeline: vk::Pipeline, 
}

impl Deref for GenericGraphicsPipeline {
    type Target = vk::Pipeline;

    fn deref(&self) -> &Self::Target {
        &self.pipeline
    }
}

pub struct GenericComputePipeline {
    pub module: vk::ShaderModule,
    pub entry_points: HashMap<&'static str, SingleEntryPointWrapper>,
}

impl Index<&'static str> for GenericComputePipeline {
    type Output = vk::Pipeline;

    fn index(&self, index: &'static str) -> &Self::Output {
        &self.entry_points[index].pipeline
    }
}

impl GenericComputePipeline {
    pub unsafe fn destroy(self, device: &lye::Device) {
        for (_, single_entry_point_wrapper) in self.entry_points {
            device.destroy_pipeline(single_entry_point_wrapper.pipeline, None);
            log::info!("destroyed single entry point wrapper '{}' compute pipeline", single_entry_point_wrapper.debug_pipeline_name);
        }
        
        device.destroy_shader_module(self.module, None);
    }
}

impl GenericGraphicsPipeline {
    pub unsafe fn destroy(self, device: &lye::Device) {
        device.destroy_pipeline(self.pipeline, None);
        device.destroy_shader_module(self.module, None);
        
        log::info!("destroyed '{}' graphic pipeline", self.debug_pipeline_name);
    }
}

pub struct PipelineCreateSettings {
    pub pipeline_debug_name: &'static str,
    pub file_name_without_extension: &'static str,
    pub wtf_kind_of_pipeline_is_this: PipelineCreateType,
    pub spec_constants: Option<Vec<u32>>
} 

pub enum PipelineCreateType {
    Graphics {
        face_culling: bool,
    },
    GraphicsMeshShader {
        face_culling: bool,
        task_shader: bool
    },
    Compute {
        entry_points: &'static [&'static str],
    }
}

pub unsafe fn create_generic_pipeline(
    raw: &[u32],
    device: &lye::Device,
    binder: &Option<lye::ext::debug_utils::Device>,
    pipeline_layout: vk::PipelineLayout,
    settings: &PipelineCreateSettings,
) -> GenericPipeline {
    let shader_module = create_shader_module(raw, device, binder, settings.pipeline_debug_name);
    let spec_constants = &settings.spec_constants;
    let pipeline_debug_name = settings.pipeline_debug_name;

    match settings.wtf_kind_of_pipeline_is_this {
        PipelineCreateType::Graphics { face_culling } => {
            let pipeline = create_graphics_pipeline(
                device,
                binder,
                shader_module,
                pipeline_layout,
                spec_constants,
                spec_constants,
                pipeline_debug_name,
                face_culling
            );

            log::info!("created '{}' graphics pipeline", pipeline_debug_name);

            GenericPipeline::Graphics(GenericGraphicsPipeline { module: shader_module, pipeline, debug_pipeline_name: pipeline_debug_name })
        },
        PipelineCreateType::GraphicsMeshShader { face_culling, task_shader } => {
            let pipeline = create_graphics_pipeline_mesh_shader(
                device,
                binder,
                shader_module,
                pipeline_layout,
                pipeline_debug_name,
                face_culling,
                task_shader,
            );

            log::info!("created '{}' graphics (mesh shader) pipeline", pipeline_debug_name);

            GenericPipeline::Graphics (GenericGraphicsPipeline { module: shader_module, pipeline, debug_pipeline_name: pipeline_debug_name })
        },
        PipelineCreateType::Compute { entry_points } => {
            log::info!("created '{}' compute pipeline", pipeline_debug_name);

            GenericPipeline::Compute(GenericComputePipeline {
                module: shader_module,
                entry_points: entry_points.iter().map(|entry_point_name| {
                    (*entry_point_name, create_single_entry_point_pipeline(device, binder, shader_module, entry_point_name, pipeline_layout, spec_constants))
                }).collect::<HashMap::<&'static str, SingleEntryPointWrapper>>()
            })
        },
    }
}

unsafe fn create_shader_module(raw: &[u32], device: &lye::Device, binder: &Option<lye::ext::debug_utils::Device>, name: &str) -> vk::ShaderModule {
    log::debug!("creating shader module for '{name}'");
    let shader_module_create_info = vk::ShaderModuleCreateInfo::default()
        .code(raw)
        .flags(vk::ShaderModuleCreateFlags::empty());

    let shader_module = device
        .create_shader_module(&shader_module_create_info, None)
        .unwrap();
    crate::debug::set_object_name(shader_module, binder, name);
    log::debug!("created shader module for '{name}'");
    shader_module
}

const DYNAMIC_STATES: &[vk::DynamicState] = &[vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR, vk::DynamicState::POLYGON_MODE_EXT];

pub unsafe fn create_graphics_pipeline_mesh_shader(
    device: &lye::Device,
    binder: &Option<lye::ext::debug_utils::Device>,
    shader_module: vk::ShaderModule,
    pipeline_layout: vk::PipelineLayout,
    name: &str,
    face_culling: bool,
    task_shader: bool,
) -> vk::Pipeline {
    let task_shader_stage_create_info = vk::PipelineShaderStageCreateInfo::default()
        .flags(vk::PipelineShaderStageCreateFlags::empty())
        .name(c"task_main")
        .stage(vk::ShaderStageFlagBits::TASK_EXT)
        .module(shader_module);


    let mesh_shader_stage_create_info = vk::PipelineShaderStageCreateInfo::default()
        .flags(vk::PipelineShaderStageCreateFlags::empty())
        .name(c"mesh_main")
        .stage(vk::ShaderStageFlagBits::MESH_EXT)
        .module(shader_module);

    let fragment_shader_stage_create_info = vk::PipelineShaderStageCreateInfo::default()
        .flags(vk::PipelineShaderStageCreateFlags::empty())
        .name(c"frag_main")
        .stage(vk::ShaderStageFlagBits::FRAGMENT)
        .module(shader_module);
    let mut stages = SmallVec::<[vk::PipelineShaderStageCreateInfo; 3]>::from_slice(&[mesh_shader_stage_create_info, fragment_shader_stage_create_info]);

    if task_shader {
        stages.push(task_shader_stage_create_info);
    }

    let dynamic_state = vk::PipelineDynamicStateCreateInfo::default()
        .dynamic_states(DYNAMIC_STATES);

    let color_attachment_formats = [vk::Format::R16G16B16A16_SFLOAT];
    let mut next = vk::PipelineRenderingCreateInfo::default()
        .color_attachment_formats(&color_attachment_formats)
        .depth_attachment_format(vk::Format::D32_SFLOAT);

    let viewport_state = vk::PipelineViewportStateCreateInfo::default().scissor_count(1).viewport_count(1);
    

    let rasterization_state = vk::PipelineRasterizationStateCreateInfo::default()
        .cull_mode(if face_culling { vk::CullModeFlags::BACK } else { vk::CullModeFlags::NONE })
        .polygon_mode(vk::PolygonMode::FILL)
        .rasterizer_discard_enable(false)
        .depth_clamp_enable(false)
        .depth_bias_enable(false)
        .line_width(1.0f32)
        .front_face(vk::FrontFace::CLOCKWISE);

    let multisample = vk::PipelineMultisampleStateCreateInfo::default()
        .alpha_to_coverage_enable(false)
        .alpha_to_one_enable(false)
        .rasterization_samples(vk::SampleCountFlagBits::TYPE_1)
        .sample_shading_enable(false);
    
    let attachment = vk::PipelineColorBlendAttachmentState::default()
        .blend_enable(false)
        .src_color_blend_factor(vk::BlendFactor::ONE)
        .src_alpha_blend_factor(vk::BlendFactor::ONE)
        .dst_color_blend_factor(vk::BlendFactor::ZERO)
        .dst_alpha_blend_factor(vk::BlendFactor::ZERO)
        .color_write_mask(vk::ColorComponentFlags::RGBA);
    let attachments = [attachment];
    let color_blend_state = vk::PipelineColorBlendStateCreateInfo::default()
        .logic_op_enable(false)
        .attachments(&attachments);

    let depth_stencil_state = vk::PipelineDepthStencilStateCreateInfo::default()
        .stencil_test_enable(false)
        .depth_write_enable(true)
        .depth_test_enable(true)
        .depth_compare_op(vk::CompareOp::LESS_OR_EQUAL);

    let graphics_pipeline_create_info = vk::GraphicsPipelineCreateInfo::default()
        .render_pass(vk::RenderPass::null())
        .dynamic_state(&dynamic_state)
        .viewport_state(&viewport_state)
        .rasterization_state(&rasterization_state)
        .multisample_state(&multisample)
        .color_blend_state(&color_blend_state)
        .depth_stencil_state(&depth_stencil_state)
        .stages(&stages)
        .layout(pipeline_layout)
        .push(&mut next);

    let pipeline = device.create_graphics_pipelines(vk::PipelineCache::null(), &[graphics_pipeline_create_info], None).unwrap()[0];
    crate::debug::set_object_name(pipeline, binder, format!("'{name}' graphics pipeline"));

    pipeline
}

pub unsafe fn create_graphics_pipeline(
    device: &lye::Device,
    binder: &Option<lye::ext::debug_utils::Device>,
    shader_module: vk::ShaderModule,
    pipeline_layout: vk::PipelineLayout,
    spec_constants_vert: &Option<Vec<u32>>,
    spec_constants_frag: &Option<Vec<u32>>,
    name: &str,
    face_culling: bool,
) -> vk::Pipeline {
    let (data, entries) = convert_spec_constants(spec_constants_vert);
    let vertex_shader_stage_specialization_info = vk::SpecializationInfo::default()
        .map_entries(&entries)
        .data(&data);
    let vertex_shader_stage_create_info = vk::PipelineShaderStageCreateInfo::default()
        .flags(vk::PipelineShaderStageCreateFlags::empty())
        .name(c"vert_main")
        .stage(vk::ShaderStageFlagBits::VERTEX)
        .module(shader_module)
        .specialization_info(&vertex_shader_stage_specialization_info);

    let (data, entries) = convert_spec_constants(spec_constants_frag);
    let fragment_shader_stage_specialization_info = vk::SpecializationInfo::default()
        .map_entries(&entries)
        .data(&data);
    let fragment_shader_stage_create_info = vk::PipelineShaderStageCreateInfo::default()
        .flags(vk::PipelineShaderStageCreateFlags::empty())
        .name(c"frag_main")
        .stage(vk::ShaderStageFlagBits::FRAGMENT)
        .module(shader_module)
        .specialization_info(&fragment_shader_stage_specialization_info);
    let stages = [vertex_shader_stage_create_info, fragment_shader_stage_create_info];

    let dynamic_state = vk::PipelineDynamicStateCreateInfo::default()
        .dynamic_states(DYNAMIC_STATES);

    let color_attachment_formats = [vk::Format::R16G16B16A16_SFLOAT];
    let mut next = vk::PipelineRenderingCreateInfo::default()
        .color_attachment_formats(&color_attachment_formats)
        .depth_attachment_format(vk::Format::D32_SFLOAT);

    let input_assembly_state = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::TRIANGLE_LIST)
        .primitive_restart_enable(false);
    let viewport_state = vk::PipelineViewportStateCreateInfo::default().scissor_count(1).viewport_count(1);
    

    let rasterization_state = vk::PipelineRasterizationStateCreateInfo::default()
        .cull_mode(if face_culling { vk::CullModeFlags::BACK } else { vk::CullModeFlags::NONE })
        .polygon_mode(vk::PolygonMode::FILL)
        .rasterizer_discard_enable(false)
        .depth_clamp_enable(false)
        .depth_bias_enable(false)
        .line_width(1.0f32)
        .front_face(vk::FrontFace::CLOCKWISE);

    let multisample = vk::PipelineMultisampleStateCreateInfo::default()
        .alpha_to_coverage_enable(false)
        .alpha_to_one_enable(false)
        .rasterization_samples(vk::SampleCountFlagBits::TYPE_1)
        .sample_shading_enable(false);
    
    let attachment = vk::PipelineColorBlendAttachmentState::default()
        .blend_enable(false)
        .src_color_blend_factor(vk::BlendFactor::ONE)
        .src_alpha_blend_factor(vk::BlendFactor::ONE)
        .dst_color_blend_factor(vk::BlendFactor::ZERO)
        .dst_alpha_blend_factor(vk::BlendFactor::ZERO)
        .color_write_mask(vk::ColorComponentFlags::RGBA);
    let attachments = [attachment];
    let color_blend_state = vk::PipelineColorBlendStateCreateInfo::default()
        .logic_op_enable(false)
        .attachments(&attachments);

    let depth_stencil_state = vk::PipelineDepthStencilStateCreateInfo::default()
        .stencil_test_enable(false)
        .depth_write_enable(true)
        .depth_test_enable(true)
        .depth_compare_op(vk::CompareOp::LESS_OR_EQUAL);

    let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();

    let graphics_pipeline_create_info = vk::GraphicsPipelineCreateInfo::default()
        .render_pass(vk::RenderPass::null())
        .dynamic_state(&dynamic_state)
        .vertex_input_state(&vertex_input)
        .input_assembly_state(&input_assembly_state)
        .viewport_state(&viewport_state)
        .rasterization_state(&rasterization_state)
        .multisample_state(&multisample)
        .color_blend_state(&color_blend_state)
        .depth_stencil_state(&depth_stencil_state)
        .stages(&stages)
        .layout(pipeline_layout)
        .push(&mut next);

    let pipeline = device.create_graphics_pipelines(vk::PipelineCache::null(), &[graphics_pipeline_create_info], None).unwrap()[0];
    crate::debug::set_object_name(pipeline, binder, format!("'{name}' graphics pipeline"));

    pipeline
}

pub unsafe fn create_single_entry_point_pipeline(
    device: &lye::Device,
    binder: &Option<lye::ext::debug_utils::Device>,
    compute_shader_module: vk::ShaderModule,
    entry_point_name: &'static str,
    pipeline_layout: vk::PipelineLayout,
    spec_constants: &Option<Vec<u32>>
) -> SingleEntryPointWrapper {
    let string = CString::from_str(entry_point_name).unwrap();

    let (data, entries) = convert_spec_constants(spec_constants);
    let specialization_info = vk::SpecializationInfo::default()
        .map_entries(&entries)
        .data(&data);

    log::info!("creating single entry point pipeline for {entry_point_name}");
    let shader_stage_create_info = vk::PipelineShaderStageCreateInfo::default()
        .flags(vk::PipelineShaderStageCreateFlags::empty())
        .name(string.as_c_str())
        .stage(vk::ShaderStageFlagBits::COMPUTE)
        .specialization_info(&specialization_info)
        .module(compute_shader_module);
            
    let compute_pipeline_create_info = vk::ComputePipelineCreateInfo::default()
        .layout(pipeline_layout)
        .stage(shader_stage_create_info);

    let compute_pipelines = device
        .create_compute_pipelines(
            vk::PipelineCache::null(),
            &[compute_pipeline_create_info],
            None,
        )
        .unwrap();
    
    crate::debug::set_object_name(compute_pipelines[0], binder, format!("entry point '{entry_point_name}' compute pipeline"));

    SingleEntryPointWrapper { pipeline: compute_pipelines[0], debug_pipeline_name: entry_point_name }
}

fn convert_spec_constants(spec_constants: &Option<Vec<u32>>) -> (Vec<u8>, Vec::<vk::SpecializationMapEntry>) {
    let mut data = Vec::<u8>::new();
    let mut specialization_entries = Vec::new();
    if let Some(spec_constants) = spec_constants {
        let mut last_offset = 0u32;
        for (i, spec) in spec_constants.iter().enumerate() {
            specialization_entries.push(vk::SpecializationMapEntry::default()
                .constant_id(i as u32)
                .offset(last_offset)
                .size(size_of::<u32>())
            );
            data.extend_from_slice(bytemuck::bytes_of(spec));
            last_offset += size_of::<u32>() as u32;
        }
    }

    (data, specialization_entries)
}

pub unsafe fn create_bindless_pipeline_layout(device: &lye::Device, binder: &Option<lye::ext::debug_utils::Device>, descriptor_set_layout: vk::DescriptorSetLayout) -> vk::PipelineLayout {
    let push_constant_range = vk::PushConstantRange::default()
        .offset(0)
        .size(128u32)
        .stage_flags(vk::ShaderStageFlags::ALL);
    let push_constant_ranges = [push_constant_range];
    
    let layouts = [descriptor_set_layout];
    let compute_pipeline_test_layout_create_info = vk::PipelineLayoutCreateInfo::default()
        .push_constant_ranges(push_constant_ranges.as_slice())
        .flags(vk::PipelineLayoutCreateFlags::empty())
        .set_layouts(&layouts);
    
    let pipeline_layout = device
        .create_pipeline_layout(&compute_pipeline_test_layout_create_info, None)
        .unwrap();

    crate::debug::set_object_name(pipeline_layout, binder, "main bindless pipeline layout");
    pipeline_layout
}




pub struct PipelineCompilationContext {
    pub device: lye::Device,
    pub debug_marker: Option<lye::ext::debug_utils::Device>,
    pub main_pipeline_layout: vk::PipelineLayout,
}

#[derive(Clone, Copy)]
pub struct PipelineCompilationStats {
    pub time_taken: f32,
    pub num_shaders_compiled: usize,
    pub num_shaders_skipped: usize,
    pub num_shaders_errors: usize,
}

struct PipelineCompilationResult {
    graphics_pipelines: HashMap<&'static str, GenericGraphicsPipeline>,
    compute_pipelines: HashMap<&'static str, GenericComputePipeline>,
    stats: PipelineCompilationStats,
    errored: bool,
}

struct RecompilationRequest {
    force_clean: bool
}

pub struct DedicatedPipelineRecompiler {
    thread: std::thread::JoinHandle<()>,
    request_channel: crossbeam::channel::Sender<RecompilationRequest>,
    result_channel: crossbeam::channel::Receiver<PipelineCompilationResult>,
    pub recompiling: bool,
    pub last_stats: Option<PipelineCompilationStats>,
}

impl DedicatedPipelineRecompiler {
    pub fn request(&mut self, force_clean: bool) {
        if !self.recompiling {
            self.request_channel.send(RecompilationRequest { force_clean }).unwrap();
            self.recompiling = true;
        }
    }

    pub fn wait(&mut self, graphics: &mut HashMap<&'static str, GenericGraphicsPipeline>, compute: &mut HashMap<&'static str, GenericComputePipeline>) {
        self.recompiling = false;
        let result = self.result_channel.recv().unwrap();

        if result.errored {
            panic!("error during initial shader compilation");
        } else {
            graphics.extend(result.graphics_pipelines);
            compute.extend(result.compute_pipelines);
            self.last_stats = Some(result.stats);
        }
    }

    pub unsafe fn try_wait(&mut self, device: &lye::Device, graphics: &mut HashMap<&'static str, GenericGraphicsPipeline>, compute: &mut HashMap<&'static str, GenericComputePipeline>) {
        if !self.recompiling {
            return;
        }

        if let Ok(result) = self.result_channel.try_recv() {
            if !result.errored {
                device.device_wait_idle().unwrap();

                for (k, new_graphics_pipeline) in result.graphics_pipelines {
                    let old_graphics_pipeline = graphics.insert(k, new_graphics_pipeline);
                
                    if let Some(old) = old_graphics_pipeline{
                        old.destroy(device);
                    }
                }
                
                for (k, new_compute_pipeline) in result.compute_pipelines {
                    let old_compute_pipeline = compute.insert(k, new_compute_pipeline);
                
                    if let Some(old) = old_compute_pipeline{
                        old.destroy(device);
                    }
                }
                
                self.last_stats = Some(result.stats);
            } else {
                log::error!("hot-reload shader compilation failed. check logs for shader errors");
                self.last_stats = Some(result.stats);
            }

            self.recompiling = false;
        }
    }
}

pub fn spool_up_dedicated_compilation_thread(settings: Vec<PipelineCreateSettings>, compiler: PipelineCompilationContext) -> DedicatedPipelineRecompiler {
    let (tx_req, rx_req) = crossbeam::channel::unbounded::<RecompilationRequest>();
    let (tx_res, rx_res) = crossbeam::channel::unbounded::<PipelineCompilationResult>();

    let thread = std::thread::spawn(move || {
        loop {                
            if let Ok(recomp_req) = rx_req.recv() {
                let result = unsafe {
                    compile_pipelines(&settings, &compiler, recomp_req)
                };

                tx_res.send(result).unwrap();
            }
        }
    });

    DedicatedPipelineRecompiler {
        thread,
        request_channel: tx_req,
        result_channel: rx_res,
        recompiling: false,
        last_stats: None,
    }
}

unsafe fn compile_pipelines(
    settings: &[PipelineCreateSettings],
    compiler: &PipelineCompilationContext,
    recomp_req: RecompilationRequest,
) -> PipelineCompilationResult {
    let compiled = crate::shader_compiler::compiler::compile_required_shaders(recomp_req.force_clean, settings);

    let crate::shader_compiler::ShaderCompilationResult {
        compiled,
        time_taken,
        num_shaders_compiled,
        num_shaders_skipped,
        num_shaders_errors,
    } = match compiled {
        Ok(data) => data,
        Err(data) => {
            return PipelineCompilationResult {
                graphics_pipelines: Default::default(),
                compute_pipelines: Default::default(),
                stats: PipelineCompilationStats { time_taken: data.time_taken, num_shaders_compiled: data.num_shaders_compiled, num_shaders_skipped: data.num_shaders_skipped, num_shaders_errors: data.num_shaders_errors },
                errored: true,
            };
        },
    };

    // compile the pipelines in parallel
    // ouug shii :eyes:
    log::info!("creating pipelines...");
    let generic_pipelines = settings.into_par_iter().filter_map(|setting| {
        let spv_file_name = setting.file_name_without_extension;

        // it is possible that the pipeline was not recompiled (cached and its dependencies have not been updated)
        let raw_bytes = compiled.get(spv_file_name)?;
    
        let len = raw_bytes.len();
        assert!(len.is_multiple_of(4));

        // align to word sizes
        // previous assertion upholds that the number of bytes is a multiple of word size
        let mut vec = vec![0u32; len / 4];
        let dst_slice = bytemuck::cast_slice_mut::<u32, u8>(vec.as_mut_slice());
        dst_slice.copy_from_slice(raw_bytes);

        let raw_words = &vec;
        let pipeline = create_generic_pipeline(raw_words, &compiler.device, &compiler.debug_marker, compiler.main_pipeline_layout, setting);
        Some((spv_file_name, pipeline))
    }).collect::<Vec<_>>();



    let mut result = PipelineCompilationResult {
        graphics_pipelines: Default::default(),
        compute_pipelines: Default::default(),
        stats: PipelineCompilationStats { time_taken, num_shaders_compiled, num_shaders_skipped, num_shaders_errors },
        errored: false,
    };

    for (spv_file_name, pipeline) in generic_pipelines {
        match pipeline {
            GenericPipeline::Graphics(generic_graphics_pipeline) => { result.graphics_pipelines.insert(spv_file_name, generic_graphics_pipeline); },
            GenericPipeline::Compute(generic_compute_pipeline) => { result.compute_pipelines.insert(spv_file_name, generic_compute_pipeline); },
        }
    }

    result
}