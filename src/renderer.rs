use ash::vk;
use bytemuck::Pod;
use bytemuck::Zeroable;
use bytemuck::bytes_of;
use bytemuck::cast_slice;
use bytesize::ByteSize;
use rand::RngExt;
use rand::SeedableRng;
use rayon::iter::IntoParallelIterator;
use rayon::iter::ParallelExtend;
use rayon::iter::ParallelIterator;
use smallvec::SmallVec;
use crate::material::GpuMaterialInfo;
use crate::model;
use crate::ray_tracing;
use crate::scene;
use crate::texture_3d;
use crate::query_pool_statistics;
use crate::debug_text;
use crate::input::Button;
use crate::input::Input;
use crate::material::Material;
use crate::movement::Movement;
use crate::per_frame_data;
use crate::physical_device::PhysicalDeviceAndScore;
use crate::samplers;
use crate::query_pool_statistics::QueryPoolStatistics;
use crate::shader_compiler;
use crate::utils::index_to_offset;
use crate::utils::offset_to_index;
use crate::terrain;
use winit::event::MouseButton;
use std::any::TypeId;
use std::borrow::Cow;
use std::collections::HashMap;
use std::collections::HashSet;
use std::ops::ControlFlow;
use std::sync::Arc;
use std::sync::Mutex;
use std::time::Duration;
use std::time::Instant;
use std::fmt::Write;
use winit::event_loop::ActiveEventLoop;
use winit::keyboard::KeyCode;
use winit::raw_window_handle::HasDisplayHandle;
use winit::window::Window;

use crate::swapchain;
use crate::pipeline;
use crate::skybox;
use crate::buffer;
use crate::instance;
use crate::physical_device;
use crate::device;
use crate::debug;
use crate::others;
use crate::per_frame_data::PerFrameData;
use crate::render_targets_data::RenderTargetsData;

const COMPUTE_POST_PROCESS: &'static str = "compute_post_process";
const BLOOM_UPSAMPLE_ENTRY_POINT: &'static str = "bloom_upsample";
const BLOOM_DOWNSAMPLE_ENTRY_POINT: &'static str = "bloom_downsample";
const WRITE_SWAPCHAIN_IMAGE_ENTRY_POINT: &'static str = "write_swapchain_image";
const COMPUTE_SKY: &str = "compute_sky";
const WRITE_CLOUDS_ENTRY_POINT: &str = "write_clouds";
const WRITE_SKYBOX_ENTRY_POINT: &str = "write_skybox";
const BLUR_AMBIENT_SKYBOX_ENTRY_POINT: &str = "blur_skybox_ambient";
const COMPUTE_FULLSCREEN: &str = "fullscreen";

const COMPUTE_SDF: &'static str = "compute_sdf";
const COMPUTE_LIGHTPROBES: &'static str = "compute_lightprobes";
pub const COMPUTE_VOXELS: &'static str = "compute_voxels";
const COMPUTE_VXGI: &'static str = "compute_vxgi";
const RASTERIZED_SKY: &str = "rasterized_background";
const RASTERIZED: &str = "rasterized";
const RASTERIZED_INSTANCED: &str = "rasterized_instanced";
const RASTERIZED_CHUNKS: &str = "rasterized_chunk";
const RASTERIZED_MS_CHUNKS: &str = "rasterized_ms_chunk";
const RASTERIZED_MS_GENERATED_GRASS_SPV: &str = "rasterized_ms_generated_grass";


macro_rules! dbgtext_writeln {
    ($dst:expr, $($arg:tt)*) => {
        writeln!($dst, $($arg)*).unwrap();
    };
}

pub struct InternalApp {
    context: crate::context::GraphicsContext,

    render_targets: RenderTargetsData,
    
    materials: Vec<Material>,
    materials_buffer: buffer::Buffer,
    tlas: ray_tracing::TopLevelAccelerationStructure,

    // scene: scene::Scene,
    terrain: terrain::Terrain,
    models: Vec<model::Model>,

    counters_of_various_types: buffer::Buffer,

    skybox: skybox::Skybox,
    uniform_buffer: buffer::Buffer,

    // debug settings
    debug_type: u32,
    click_type: u32,
    wireframe: bool,
    toggles_bitmask: u32,
    debug_text: debug_text::DebugText,

    // other CPU stuff
    pub was_resized: bool,
    pub window: Arc<Window>,
    pub input: Input,    
    last_frame_cpu_cmd_record_duration: Duration,
    movement: Movement,
    frame_count: u64,
    sun: vek::Vec3<f32>,
    args: crate::Args,
}


impl InternalApp {
    pub unsafe fn new(event_loop: &ActiveEventLoop, args: crate::Args) -> Self {
        let window = Arc::new(event_loop
            .create_window(Window::default_attributes())
            .unwrap());

        if args.fullscreen {
            window.set_fullscreen(Some(winit::window::Fullscreen::Borderless(None)));
        }

        window.set_cursor_visible(false);
        let raw_display_handle = window.display_handle().unwrap().as_raw();

        let mut extent = vk::Extent2D {
            width: 800,
            height: 600,
        };

        if args.fullscreen {
            extent = vk::Extent2D {
                width: window.inner_size().width,
                height: window.inner_size().height,
            }
        }

        let mut ctx = crate::context::GraphicsContext::new(Some(crate::context::SurfaceSettings {
            raw_display_handle,
            window: window.clone()
        }));

        for i in 0..ctx.frames_in_flight.len() {
            let chunk_generation: crate::terrain::PerFrameChunkGenerationData = crate::terrain::PerFrameChunkGenerationData::create(&ctx);
            let readback_buffer = buffer::create_buffer_with_location_with_flags_super(&ctx, size_of::<u32>() * 10, "debug readback buffer", vk::BufferUsageFlags::STORAGE_BUFFER, gpu_allocator::MemoryLocation::GpuToCpu);

            let per_frame_data = ctx.frames_in_flight[i].as_mut().unwrap();

            per_frame_data.other_data.insert(TypeId::of::<crate::terrain::PerFrameChunkGenerationData>(), Box::new(chunk_generation));
            per_frame_data.other_data.insert(TypeId::of::<crate::buffer::Buffer>(), Box::new(readback_buffer));
        }

        let skybox = skybox::create_skybox(&ctx);
        log::info!("created skybox");

        let mut render_targets = RenderTargetsData::create_constant_descriptor_sets();
        render_targets.recreate_rt_images_and_image_views_and_update_descriptor_sets(&ctx, extent, args.downscale_factor);
        log::info!("created constant descriptor sets");

        let terrain = terrain::Terrain::create(&ctx);
        
        let cmd = others::begin_recording(&ctx);
        let mut writer = buffer::begin_buffer_writer(&ctx);

        let models = vec![
            model::Model::new(vek::Vec3::new(0f32, 20f32, 0f32), "sphere.obj", &ctx, 0, cmd, &mut writer),
            model::Model::new(vek::Vec3::new(10f32, 20f32, 0f32), "not_so_sphere.obj", &ctx, 1, cmd, &mut writer),
            model::Model::new(vek::Vec3::new(-10f32, 20f32, 0f32), "modular_industrial_pipes_01_1k.obj", &ctx, 2, cmd, &mut writer),
            model::Model::new(vek::Vec3::new(-30f32, 20f32, 0f32), "namaqualand_boulder_02_1k.obj", &ctx, 0, cmd, &mut writer),
            model::Model::new(vek::Vec3::new(-40f32, 20f32, 0f32), "ingot_mesh.obj", &ctx, 1, cmd, &mut writer),
            model::Model::new(vek::Vec3::new(-50f32, 20f32, 0f32), "dust_mesh_a.obj", &ctx, 2, cmd, &mut writer),     
            model::Model::new(vek::Vec3::new(0f32, 18f32, 0f32), "rough_plane.obj", &ctx, 0, cmd, &mut writer),         
            model::Model::new(vek::Vec3::new(0f32, 30f32, 0f32), "space_thing.obj", &ctx, 0, cmd, &mut writer),     
            model::Model::new(vek::Vec3::new(0f32, 40f32, 0f32), "rock1.obj", &ctx, 0, cmd, &mut writer),     
            model::Model::new(vek::Vec3::new(0f32, 50f32, 0f32), "rock2.obj", &ctx, 0, cmd, &mut writer),     
            
        ];

        others::end_recording_and_submit(&ctx, cmd);
        buffer::end_buffer_writer(&ctx, writer);

        let tlas = ray_tracing::pre_create_tlas(&ctx);

        // let tesselation_buffer = tesselation::precompute_tesselation_buffer(&mut ctx);

        let uniform_buffer = buffer::create_buffer_gpu_with_flags_super(
            &ctx,
            size_of::<pipeline::PerFrameUniformData>(),
            "per frame uniform buffer",
            vk::BufferUsageFlags::UNIFORM_BUFFER | vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST
        );

        // let scene = scene::Scene::new(&mut ctx);
        let counters_of_various_types = buffer::create_buffer_gpu_default_flags(&ctx, size_of::<u32>() * 100, "counters");


        // this call can fail on x11
        // though, for some reason, doing this at the end (here) does not result in that error
        // shrug
        let cursor_grab_res = window
            .set_cursor_grab(winit::window::CursorGrabMode::Confined);
        if let Err(err) = cursor_grab_res {
            log::warn!("cursor grab error: {err}");
        }

        let material_names = vec!["metal/metal_0077", "ground/ground_0029", "metal_2/metal_0066", "ground_2/ground_0019"];
        let zipped_material_names = vec!["rocks_ground_02", "rocks_ground_06", "rocky_trail_02"];

        let mut materials = Vec::<Material>::new();
        materials.par_extend(material_names.into_par_iter().map(|name| Material::new(&ctx, name)));
        materials.par_extend(zipped_material_names.into_par_iter().map(|name| Material::new_packed_zip(&ctx, name)));

        let materials_buffer = buffer::create_buffer_gpu_with_flags_super(&ctx, materials.len() * size_of::<GpuMaterialInfo>(), "gpu materials buffer", vk::BufferUsageFlags::TRANSFER_DST);
        let debug_text = debug_text::DebugText::new(&ctx);

        Self {
            tlas,
            counters_of_various_types,

            // scene,

            materials_buffer,
            materials,

            last_frame_cpu_cmd_record_duration: Default::default(),
            frame_count: 0,
            click_type: 0,
            input: Default::default(),
            movement: Movement::new(),
            window,
            render_targets,
            skybox,
            was_resized: false,
            sun: vek::Vec3::new(1f32, 0.3f32,0.5f32).normalized(),
            debug_type: 0,
            // stats: query_pool_statistics::QueryPoolStatistics::new(),
            args,
            wireframe: false,
            toggles_bitmask: 1u32 | 2u32,
            debug_text,
            uniform_buffer,
            terrain,
            models,
            context: ctx,
        }
    }

    pub unsafe fn recreate_swapchain(&mut self) {
        log::warn!("recreating swapchain");
        self.was_resized = false;
        self.context.device.device_wait_idle().unwrap();

        let width = self.window.inner_size().width;
        let height = self.window.inner_size().height;
        let extent = vk::Extent2D { width, height };
        
        self.context.try_recreate_swapchain();

        let mut tmp = self.context.allocator.lock().unwrap();
        self.render_targets.destroy_rt_images_and_image_views(&self.context.device, &mut tmp);
        drop(tmp);

        let ctx = &self.context;
        self.render_targets.recreate_rt_images_and_image_views_and_update_descriptor_sets(&ctx, extent, self.args.downscale_factor);
        self.context.device.device_wait_idle().unwrap();
    }

    pub unsafe fn pre_render(&mut self, delta: f32) -> ControlFlow<()> {
        let size = self.window.inner_size().cast::<f32>();
        self.movement.update(&self.input, size.width / size.height, delta);
        if self.input.get_button(KeyCode::F5).pressed() {
            if self.window.fullscreen().is_none() {
                self
                    .window
                    .set_fullscreen(Some(winit::window::Fullscreen::Borderless(None)));
            } else {
                self.window.set_fullscreen(None);
            }
        }
        if self.input.get_button(Button::Keyboard(KeyCode::KeyH)).pressed() {
            self.debug_type = (self.debug_type as i32 + 1).rem_euclid(8) as u32;
        }
        if self.input.get_button(Button::Keyboard(KeyCode::KeyG)).pressed() {
            self.debug_type = (self.debug_type as i32 - 1).rem_euclid(8) as u32;
        }
        if self.input.get_button(Button::Keyboard(KeyCode::Tab)).pressed() {
            self.click_type = (self.click_type + 1).rem_euclid(3);
        }
        if self.input.get_button(Button::Keyboard(KeyCode::KeyT)).pressed() {
            self.wireframe = !self.wireframe; 
        }

        // TODO: make this better rofl
        if self.input.get_button(Button::Keyboard(KeyCode::Digit1)).pressed() {
            self.toggles_bitmask ^= 1;
        }
        if self.input.get_button(Button::Keyboard(KeyCode::Digit2)).pressed() {
            self.toggles_bitmask ^= 2;
        }
        if self.input.get_button(Button::Keyboard(KeyCode::Digit3)).pressed() {
            self.toggles_bitmask ^= 4;
        }
        if self.input.get_button(Button::Keyboard(KeyCode::Digit4)).pressed() {
            self.toggles_bitmask ^= 8;
        }
        if self.input.get_button(Button::Keyboard(KeyCode::Digit5)).pressed() {
            self.toggles_bitmask ^= 16;
        }

        if self.input.get_button(Button::Keyboard(KeyCode::KeyR)).pressed() {
            self.context.recompiler.request();
        }

        if self.input.get_button(Button::Keyboard(KeyCode::KeyK)).pressed() {
            self.terrain.force_recompute();
        }


        if self.input.get_button(Button::Keyboard(KeyCode::KeyJ)).pressed() {
            // let report = self.allocator.generate_report();
            // log::debug!("{:?}", report);
        }
        if self.input.get_button(Button::Mouse(MouseButton::Middle)).held() {
            self.sun = self.movement.forward();
        }
        if self.input.get_button(Button::Keyboard(KeyCode::KeyQ)).pressed() {
            return ControlFlow::Break(());
        }

        ControlFlow::Continue(())
    }

    pub unsafe fn render(&mut self, delta: f32, elapsed: f32) {
        let acquire = self.context.acquire(&mut self.frame_count, &mut self.was_resized);
    
        let data = if let Some(acquire) = acquire {
            acquire
        } else {
            self.recreate_swapchain();
            return;
        };

        let crate::context::SwapchainAcquireInfo {
            swapchain_image,
            swapchain_image_view,
            render_finished_semaphore,
            acquired_swapchain_image_index,
            frame_in_flight_index,
            mut per_frame_data,
            ..
        } = data;

        let PerFrameData {
            main_descriptor_set,
            end_fence,
            cmd,
            query_pool,
            pipeline_statistics_query_pool,
            scratch_buffer,
            present_complete_semaphore,
            other_data,
        } = &mut per_frame_data;

        let main_descriptor_set = *main_descriptor_set;
        let end_fence = *end_fence;
        let cmd = *cmd;

        let hash_map = other_data;

        let mut disjoint = hash_map.get_disjoint_mut([
            &TypeId::of::<crate::terrain::PerFrameChunkGenerationData>(),
            &TypeId::of::<crate::buffer::Buffer>()
        ]);

        let chunk_generation = disjoint[0].take().unwrap().downcast_mut::<crate::terrain::PerFrameChunkGenerationData>().unwrap();
        let readback_buffer = disjoint[1].take().unwrap().downcast_mut::<crate::buffer::Buffer>().unwrap();
        

        let mut storage_images_allocator = per_frame_data::PerFrameAllocator::new();
        storage_images_allocator.push(swapchain_image_view);
        storage_images_allocator.push(self.render_targets.rendered_image_view);
        storage_images_allocator.push(self.skybox.skybox_array_image_view);
        storage_images_allocator.push(self.skybox.ambient_skybox_array_image_view);
        storage_images_allocator.push(self.skybox.clouds_image_view);
        storage_images_allocator.push(chunk_generation.readback_voxel_image.image_view);
                
        // add bloom storage image views
        let bloom_storage_images_start_index = storage_images_allocator.current();
        for bloom_storage_image_view in self.render_targets.bloom_mip_image_views.iter() {
            storage_images_allocator.push(*bloom_storage_image_view);
        }

        // create bindless descriptor write for storage buffers
        let storage_buffer_infos = vec![
            vk::DescriptorBufferInfo::default()
                .buffer(self.uniform_buffer.buffer)
                .offset(0)
                .range(vk::WHOLE_SIZE),
            vk::DescriptorBufferInfo::default()
                .buffer(self.debug_text.buffer.buffer)
                .offset(0)
                .range(vk::WHOLE_SIZE),
            vk::DescriptorBufferInfo::default()
                .buffer(readback_buffer.buffer)
                .offset(0)
                .range(vk::WHOLE_SIZE),
            vk::DescriptorBufferInfo::default()
                .buffer(self.materials_buffer.buffer)
                .offset(0)
                .range(vk::WHOLE_SIZE),
            /*
            vk::DescriptorBufferInfo::default()
                .buffer(self.scene.gpu_packed_aabbs_buffer.buffer)
                .offset(0)
                .range(vk::WHOLE_SIZE),
            vk::DescriptorBufferInfo::default()
                .buffer(self.scene.primitive_flat_buffer.buffer)
                .offset(0)
                .range(vk::WHOLE_SIZE),
            vk::DescriptorBufferInfo::default()
                .buffer(self.counters_of_various_types.buffer)
                .offset(0)
                .range(vk::WHOLE_SIZE),
            vk::DescriptorBufferInfo::default()
                .buffer(self.scene.inverse_transforms_buffer.buffer)
                .offset(0)
                .range(vk::WHOLE_SIZE),
            vk::DescriptorBufferInfo::default()
                .buffer(self.scene.chunk_buffer_lookup.buffer)
                .offset(0)
                .range(vk::WHOLE_SIZE),
            vk::DescriptorBufferInfo::default()
                .buffer(self.scene.bvh_nodes_buffer.buffer)
                .offset(0)
                .range(vk::WHOLE_SIZE),
            vk::DescriptorBufferInfo::default()
                .buffer(self.scene.bvh_primitive_indices_lookup_buffer.buffer)
                .offset(0)
                .range(vk::WHOLE_SIZE),
            */
        ];

        let storage_buffer_write = vk::WriteDescriptorSet::default()
            .descriptor_count(storage_buffer_infos.len() as u32)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .dst_binding(1)
            .dst_set(main_descriptor_set)
            .buffer_info(&storage_buffer_infos);

        // create bindless descriptor write for image samplers
        let mut sampled_images_allocator = per_frame_data::PerFrameAllocator::new();
        sampled_images_allocator.push(self.skybox.skybox_image_view);
        sampled_images_allocator.push(self.skybox.ambient_skybox_image_view);
        sampled_images_allocator.push(self.skybox.clouds_image_view);
        sampled_images_allocator.push(self.render_targets.rendered_image_view);
        
        // add bloom sampled image views
        let bloom_sampled_images_entire_bloom_image_index = sampled_images_allocator.push(self.render_targets.entire_bloom_image_view);
        let bloom_sampled_images_specific_mip_image_views_start_index = bloom_sampled_images_entire_bloom_image_index + 1;
        for bloom_sampled_image_view in self.render_targets.bloom_mip_image_views.iter() {
            sampled_images_allocator.push(*bloom_sampled_image_view);
        }

        // add material sampled image views
        for material in self.materials.iter_mut() {
            material.add_per_frame_sampled_images(&mut sampled_images_allocator);
        }

        // constant as above
        let rendered_image_sampler_index = 3;

        let samplers = [
            vk::DescriptorImageInfo::default()
                .sampler(self.context.samplers.nearest),
            vk::DescriptorImageInfo::default()
                .sampler(self.context.samplers.linear_unclamped),
            vk::DescriptorImageInfo::default()
                .sampler(self.context.samplers.linear_clamped)
        ];
        let sampler_states_write = vk::WriteDescriptorSet::default()
            .descriptor_count(samplers.len() as u32)
            .descriptor_type(vk::DescriptorType::SAMPLER)
            .dst_binding(3)
            .dst_set(main_descriptor_set)
            .image_info(&samplers);

        
        let tlases = [self.tlas.data.acceleration_structure];
        let mut acceleration_structure_write_tmp = vk::WriteDescriptorSetAccelerationStructureKHR::default()
            .acceleration_structures(&tlases);

        let acceleration_structure_write = vk::WriteDescriptorSet::default()
            .descriptor_count(1)
            .descriptor_type(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR)
            .dst_set(main_descriptor_set)
            .dst_binding(4)
            .push_next(&mut acceleration_structure_write_tmp);

        let device = &self.context.device;
        
        device.update_descriptor_sets(&[
            storage_images_allocator.to_descriptor_bindings(main_descriptor_set, vk::DescriptorType::STORAGE_IMAGE, 0),
            storage_buffer_write,
            sampled_images_allocator.to_descriptor_bindings(main_descriptor_set, vk::DescriptorType::SAMPLED_IMAGE, 2),
            sampler_states_write,
            acceleration_structure_write],
            &[]
        );


        let cmd_buffer_begin_info = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        device.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty()).unwrap();
        device.begin_command_buffer(cmd, &cmd_buffer_begin_info).unwrap();
        let cpu_cmd_record_start = Instant::now();
        
        // TODO: UNCOMMENT THESE ARE IMPORTANT!!!
        // device.cmd_reset_query_pool(cmd, query_pool, 0, query_pool_statistics::NUM_TIMESTAMP_QUERIES as u32);
        // device.cmd_reset_query_pool(cmd, pipeline_statistics_query_pool, 0, 1);
        
        device.cmd_fill_buffer(cmd, self.counters_of_various_types.buffer, 0, vk::WHOLE_SIZE, 0);
                        
        let subresource_range = vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .level_count(1)
            .layer_count(1);

        if self.context.recompiler.recompiling {
            dbgtext_writeln!(&mut self.debug_text, "SHADERS RECOMPILING ...");
        } else {
            if self.context.recompiler.errored {
                dbgtext_writeln!(&mut self.debug_text, "SHADER COMPILATION ERROR CHECK LOGS");
            
            } else {
                dbgtext_writeln!(&mut self.debug_text, "COMPILED SHADERS IN {:.2}s", self.context.recompiler.last_time_taken);
            }
        }

        /*
        dbgtext_writeln!(&mut self.debug_text, "CPU delta: {:.2}ms", delta*1000f32);
        dbgtext_writeln!(&mut self.debug_text, "CPU command buffer record duration: {:.2}ms", self.last_frame_cpu_cmd_record_duration.as_micros() as f32 / 1000.0f32);
        dbgtext_writeln!(&mut self.debug_text, "CPU fence wait duration: {:.2}ms", (post_wait_for_fence - pre_wait_for_fence).as_micros() as f32 / 1000.0f32);
        dbgtext_writeln!(&mut self.debug_text, "CPU fence acquire swapchain duration: {:.2}ms", (post_acquire_swapchain - pre_acquire_swapchain).as_micros() as f32 / 1000.0f32);

        self.stats.add_to_debug_text(&mut self. debug_text);

        dbgtext_writeln!(&mut self.debug_text, "pos: {:.2}", self.movement.position);
        dbgtext_writeln!(&mut self.debug_text, "debug type: {}", self.debug_type);
        dbgtext_writeln!(&mut self.debug_text, "click type: {}", self.click_type);
        dbgtext_writeln!(&mut self.debug_text, "toggles bitmask: {:#032b}", self.toggles_bitmask);
        dbgtext_writeln!(&mut self.debug_text, "wireframe: {}", self.wireframe);
        dbgtext_writeln!(&mut self.debug_text, "updating frustum: {}", self.movement.update_frustum);

        let report = ctx.allocator.lock().unwrap().generate_report();
        let reserved_bytes = ByteSize::b(report.total_reserved_bytes).display().iec();
        let allocated_bytes = ByteSize::b(report.total_reserved_bytes).display().iec();
        dbgtext_writeln!(&mut self.debug_text, "reserved bytes: {}", reserved_bytes);
        dbgtext_writeln!(&mut self.debug_text, "allocated bytes: {}", allocated_bytes);

        let terrain_stats = self.terrain.stats();

        dbgtext_writeln!(&mut self.debug_text, "chunks: {}", terrain_stats.num_chunks);
        dbgtext_writeln!(&mut self.debug_text, "nodes: {}", terrain_stats.num_nodes);
        dbgtext_writeln!(&mut self.debug_text, "requested: {}", terrain_stats.num_chunks_requested);
        dbgtext_writeln!(&mut self.debug_text, "to remove: {}", terrain_stats.num_chunks_to_remove);

        dbgtext_writeln!(&mut self.debug_text, "vertex: {}", terrain_stats.persistent_renderer_stats.vertices_sub_buffer_allocator_stats);
        dbgtext_writeln!(&mut self.debug_text, "index: {}", terrain_stats.persistent_renderer_stats.indices_sub_buffer_allocator_stats);
        */

        /*
        dbgtext_writeln!(&mut self.debug_text, "chunks in use: {}", self.scene.chunks.iter().filter(|x| x.used).count());
        dbgtext_writeln!(&mut self.debug_text, "total primitives: {}", self.scene.primitive_flat_list.len());
        dbgtext_writeln!(&mut self.debug_text, "total BVH nodes: {}", self.scene.bvh.nodes.len());
        dbgtext_writeln!(&mut self.debug_text, "max BVH depth: {}", if self.scene.bvh.nodes.is_empty() { 0 } else { self.scene.bvh.depth(0) });
        */


        /*
        if self.args.readback_performance_queries {
            let readback_buffer_readback_barrier = vk::BufferMemoryBarrier2::default()
                .buffer(readback_buffer.buffer)
                .src_access_mask(vk::AccessFlags2::MEMORY_WRITE | vk::AccessFlags2::MEMORY_READ)
                .dst_access_mask(vk::AccessFlags2::MEMORY_WRITE | vk::AccessFlags2::MEMORY_READ)
                .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .src_queue_family_index(self.queue_family_index)
                .dst_queue_family_index(self.queue_family_index)
                .size(vk::WHOLE_SIZE);
            let buffer_memory_barriers = [readback_buffer_readback_barrier];
            let dep = vk::DependencyInfo::default().buffer_memory_barriers(&buffer_memory_barriers);
            self.device.cmd_pipeline_barrier2(cmd, &dep);

            let data = readback_buffer.allocation.mapped_slice_mut().unwrap();
            let readback_debug_buffer_data = cast_slice::<u8, u32>(data); 

            
            const MS_IN_SECOND: f64 = 1000f64;
            const MILLION: f64 = 1_000_000f64;
            
            let million_sdf_calls = readback_debug_buffer_data[0] as f64 / MILLION;
            dbgtext_writeln!(&mut self.debug_text, "SDF calls (millions): {:.2}", million_sdf_calls);
            
            let million_traced_rays = readback_debug_buffer_data[1] as f64 / MILLION;
            dbgtext_writeln!(&mut self.debug_text, "rays traced (millions): {:.2}", million_traced_rays);

            dbgtext_writeln!(&mut self.debug_text, "million rays per second: {:.2}", (million_traced_rays / (self.stats.get_compute_region_duration_in_ms()) * MS_IN_SECOND));

            let million_bvh_primitive_sdf_calls = readback_debug_buffer_data[2] as f64 / MILLION;
            let million_bvh_inner_loop_calls = readback_debug_buffer_data[3] as f64 / MILLION;
            
            dbgtext_writeln!(&mut self.debug_text, "million BVH primitive SDF calls: {:.2}", million_bvh_primitive_sdf_calls);
            dbgtext_writeln!(&mut self.debug_text, "million BVH inner-loop calls: {:.2}", million_bvh_inner_loop_calls);
            
            

            // clear data for next frame
            data.fill(0);
        }
        */

        
        // self.debug_text.update_debug_text(&ctx.device, cmd);        

        let gpu_material_data = self.materials.iter().map(|x| GpuMaterialInfo::from_material(x)).collect::<Vec<_>>();
        buffer::write_with_scratch_buffer(&self.context, cmd, scratch_buffer, cast_slice(&gpu_material_data), self.materials_buffer.buffer, 0);

        // ray_tracing::rebuild_tlas(dynamic_instances.iter().cloned(), &self.tlas, &mut ctx, cmd, scratch_buffer);

        // self.scene.update(elapsed);
        // scene::rebuild_gpu_scene(&mut self.scene, cmd, scratch_buffer, &mut ctx, self.movement.position);

        // bind the descriptor set for subsequent pipelines
        device.cmd_bind_descriptor_sets(
            cmd,
            vk::PipelineBindPoint::COMPUTE,
            self.context.main_pipeline_layout,
            0,
            &[main_descriptor_set],
            &[],
        );
        device.cmd_bind_descriptor_sets(
            cmd,
            vk::PipelineBindPoint::GRAPHICS,
            self.context.main_pipeline_layout,
            0,
            &[main_descriptor_set],
            &[],
        );

        let size = self.window.inner_size();
        let window_size_no_downscale = vek::Vec2::<u32>::new(size.width, size.height);
        let size = vek::Vec2::<u32>::new(size.width, size.height) / self.args.downscale_factor;

        let size_f32 = size.map(|x| x as f32);

        

        let uniform_per_frame_data = pipeline::PerFrameUniformData {
            view_matrix: self.movement.view_matrix,
            projection_matrix: self.movement.proj_matrix,
            view_projection_matrix: self.movement.proj_matrix * self.movement.view_matrix,
            inv_view_matrix: self.movement.view_matrix.inverted(),
            inv_projection_matrix: self.movement.proj_matrix.inverted(),
            screen_resolution: size_f32,
            position: self.movement.position.with_w(0f32),
            forward: self.movement.forward().with_w(0f32),
            
            sun: self.sun.normalized().with_w(0f32),
            camera_frustum_planes: self.movement.camera_frustum_planes,
            debug_type: self.debug_type,
            time: elapsed,
            toggles_bitmask: self.toggles_bitmask,

            frame_count: self.frame_count,

            _padding: Default::default(),
            _padding2: Default::default(),
            
        };

        device.cmd_update_buffer(cmd, self.uniform_buffer.buffer, 0, bytes_of(&uniform_per_frame_data));

        let push_constants = pipeline::PostProcessPushConstants {
            bloom_sampled_images_entire_bloom_image_view_start: bloom_sampled_images_entire_bloom_image_index,
        };

        let ctx = &self.context;
        let queue_family_index = self.context.queue_family_index;

        device.cmd_push_constants(
            cmd,
            ctx.main_pipeline_layout,
            vk::ShaderStageFlags::ALL,
            0,
            bytes_of(&push_constants)
        );


        let uniform_buffer_barrier = vk::BufferMemoryBarrier2::default()
            .buffer(self.uniform_buffer.buffer)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::MEMORY_WRITE)
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_queue_family_index(queue_family_index)
            .dst_queue_family_index(queue_family_index)
            .size(vk::WHOLE_SIZE);
        let debug_text_buffer_barrier = vk::BufferMemoryBarrier2::default()
            .buffer(self.debug_text.buffer.buffer)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::MEMORY_WRITE)
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_queue_family_index(queue_family_index)
            .dst_queue_family_index(queue_family_index)
            .size(vk::WHOLE_SIZE);
        let materials_gpu_buffer_barrier = vk::BufferMemoryBarrier2::default()
            .buffer(self.materials_buffer.buffer)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::MEMORY_WRITE)
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_queue_family_index(queue_family_index)
            .dst_queue_family_index(queue_family_index)
            .size(vk::WHOLE_SIZE);
        /*
        let gpu_packed_aabbs_buffer = vk::BufferMemoryBarrier2::default()
            .buffer(self.scene.gpu_packed_aabbs_buffer.buffer)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::MEMORY_WRITE)
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_queue_family_index(self.queue_family_index)
            .dst_queue_family_index(self.queue_family_index)
            .size(vk::WHOLE_SIZE);
        let primitive_flat_buffer_barrier = vk::BufferMemoryBarrier2::default()
            .buffer(self.scene.primitive_flat_buffer.buffer)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::MEMORY_WRITE)
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_queue_family_index(self.queue_family_index)
            .dst_queue_family_index(self.queue_family_index)
            .size(vk::WHOLE_SIZE);
        let inv_transform_buffer_barrier = vk::BufferMemoryBarrier2::default()
            .buffer(self.scene.inverse_transforms_buffer.buffer)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::MEMORY_WRITE)
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_queue_family_index(self.queue_family_index)
            .dst_queue_family_index(self.queue_family_index)
            .size(vk::WHOLE_SIZE);
        let chunk_buffer_lookup_barrier = vk::BufferMemoryBarrier2::default()
            .buffer(self.scene.chunk_buffer_lookup.buffer)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::MEMORY_WRITE)
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_queue_family_index(self.queue_family_index)
            .dst_queue_family_index(self.queue_family_index)
            .size(vk::WHOLE_SIZE);
        let bvh_buffer_barrier = vk::BufferMemoryBarrier2::default()
            .buffer(self.scene.bvh_nodes_buffer.buffer)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::MEMORY_WRITE)
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_queue_family_index(self.queue_family_index)
            .dst_queue_family_index(self.queue_family_index)
            .size(vk::WHOLE_SIZE);
        let bvh_indices_lookup_buffer_barrier = vk::BufferMemoryBarrier2::default()
            .buffer(self.scene.bvh_primitive_indices_lookup_buffer.buffer)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::MEMORY_WRITE)
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_queue_family_index(self.queue_family_index)
            .dst_queue_family_index(self.queue_family_index)
            .size(vk::WHOLE_SIZE);
        */

        let counters_of_various_types_buffer_barrier = vk::BufferMemoryBarrier2::default()
            .buffer(self.counters_of_various_types.buffer)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::MEMORY_WRITE)
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_queue_family_index(queue_family_index)
            .dst_queue_family_index(queue_family_index)
            .size(vk::WHOLE_SIZE);
        let buffer_memory_barriers = [
            uniform_buffer_barrier,
            debug_text_buffer_barrier,
            materials_gpu_buffer_barrier,
            counters_of_various_types_buffer_barrier,
            /*
            gpu_packed_aabbs_buffer,
            bvh_buffer_barrier,
            bvh_indices_lookup_buffer_barrier,
            primitive_flat_buffer_barrier,
            inv_transform_buffer_barrier,
            chunk_buffer_lookup_barrier,
            */
        ];


        let image_memory_barriers = [];
        let dep = vk::DependencyInfo::default().buffer_memory_barriers(&buffer_memory_barriers).image_memory_barriers(&image_memory_barriers);
        device.cmd_pipeline_barrier2(cmd, &dep);

        
        self.terrain.stuff(self.movement.position);
        self.terrain.frame(&ctx, scratch_buffer, cmd, chunk_generation, &self.context.compute_pipelines);

        // self.device.cmd_write_timestamp2(cmd, vk::PipelineStageFlags2::ALL_COMMANDS, query_pool, query_pool_statistics::ENTIRE_FRAME_QUERY_START);
        
        
        device.cmd_bind_pipeline(
            cmd,
            vk::PipelineBindPoint::COMPUTE,
            self.context.compute_pipelines[COMPUTE_SKY][WRITE_CLOUDS_ENTRY_POINT],
        );

        device.cmd_dispatch(cmd, skybox::CLOUDS_RESOLUTION.div_ceil(8), skybox::CLOUDS_RESOLUTION.div_ceil(8), 1);

        device.cmd_bind_pipeline(
            cmd,
            vk::PipelineBindPoint::COMPUTE,
            self.context.compute_pipelines[COMPUTE_SKY][WRITE_SKYBOX_ENTRY_POINT]
        );

        device.cmd_dispatch(cmd, skybox::SKYBOX_RESOLUTION.div_ceil(8), skybox::SKYBOX_RESOLUTION.div_ceil(8), 6);
        
        // self.device.cmd_write_timestamp2(cmd, vk::PipelineStageFlags2::ALL_COMMANDS, query_pool, query_pool_statistics::SKYBOX_PASS_TO_SDF_PASS_QUERY);
        /*
        scene::dispatch_compute_chunk_sdf(
            self.frame_count,
            &mut self.scene.chunks,
            cmd,
            self.compute_pipelines[COMPUTE_SDF]["compute_chunk_sdf"],
            &ctx
        );
        */

        let skybox_subresource_range = vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .level_count(1)
            .layer_count(6);
        let clouds_subresource_range = vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .level_count(1)
            .layer_count(1);
        let skybox_image_barrier = vk::ImageMemoryBarrier2::default()
            .old_layout(vk::ImageLayout::GENERAL)
            .new_layout(vk::ImageLayout::GENERAL)
            .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_queue_family_index(queue_family_index)
            .dst_queue_family_index(queue_family_index)
            .image(self.skybox.skybox_image)
            .subresource_range(skybox_subresource_range);
        let clouds_image_barrier = vk::ImageMemoryBarrier2::default()
            .old_layout(vk::ImageLayout::GENERAL)
            .new_layout(vk::ImageLayout::GENERAL)
            .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_queue_family_index(queue_family_index)
            .dst_queue_family_index(queue_family_index)
            .image(self.skybox.clouds_image)
            .subresource_range(clouds_subresource_range);
        let image_memory_barriers = [skybox_image_barrier, clouds_image_barrier];
        let dep = vk::DependencyInfo::default().image_memory_barriers(&image_memory_barriers);
        device.cmd_pipeline_barrier2(cmd, &dep);

        device.cmd_bind_pipeline(
            cmd,
            vk::PipelineBindPoint::COMPUTE,
            self.context.compute_pipelines[COMPUTE_SKY][BLUR_AMBIENT_SKYBOX_ENTRY_POINT]
        );

        device.cmd_dispatch(cmd, skybox::AMBIENT_SKYBOX_RESOLUTION, skybox::AMBIENT_SKYBOX_RESOLUTION, 6);
        

        device.cmd_dispatch(cmd, skybox::AMBIENT_SKYBOX_RESOLUTION.div_ceil(8), skybox::AMBIENT_SKYBOX_RESOLUTION.div_ceil(8), 6);

        let left = self.input.get_button(Button::Mouse(MouseButton::Left)).pressed();
        if left {
            self.terrain.edit(self.movement.position + self.movement.forward());
        }
        // let right = self.input.get_button(Button::Mouse(MouseButton::Right)).pressed();
        
        /*
        if  left {
            let pos = self.movement.position + self.movement.forward() * 5f32;

            // let rot = crate::utils::look_at(self.movement.position, self.movement.position + self.movement.forward().with_y(0f32));
            let rot = vek::Quaternion::<f32>::identity();
            let prim = self.scene.create_primitive(
                pos,
                rot,
                1f32,
                self.click_type,
            );     
            let transform = &self.scene.transforms[self.scene.primitive_flat_list[prim as usize].transform_index as usize];

            for chunk_position in scene::compute_chunks_overlap_with_transform(&transform) {
                if let Some(idx) = self.scene.chunk_positions_to_indices.get(&chunk_position) {
                    // make it super extra stale to force a refresh
                    self.scene.chunks[*idx as usize].last_frame_refreshed = 0;
                }
            }
        }
        */
        /*
        if right {
            let pos = glam::Vec3A::from_array(self.movement.position.into_array());
            let dir = glam::Vec3A::from_array(self.movement.forward().into_array());
            
            let ray = obvhs::ray::Ray::new_inf(pos, dir);            

            // Traverse the BVH, finding the closest hit.
            let mut ray_hit = obvhs::ray::RayHit::none();
            if self.scene.bvh.ray_traverse(ray, &mut ray_hit, |ray, id| {
                // FIXME: since we do not have a CPU representation of the SDFs, this might be tricky. hm.
                // we could also just, do all physics and collision related things on the GPU
                return 0f32
            }) {
                let primitive = self.scene.bvh.primitive_indices[ray_hit.primitive_id as usize] as usize;
                let removed_primitive = self.scene.primitive_flat_list.remove(primitive);

                let transform = &self.scene.transforms[removed_primitive.transform_index as usize];

                for chunk_position in scene::compute_chunks_overlap_with_transform(&transform) {
                    if let Some(idx) = self.scene.chunk_positions_to_indices.get(&chunk_position) {
                        // make it super extra stale to force a refresh
                        self.scene.chunks[*idx as usize].last_frame_refreshed = 0;
                    }
                }
            }
        }
        */

        /*
        self.device.cmd_bind_pipeline(
            cmd,
            vk::PipelineBindPoint::COMPUTE,
            self.compute_pipelines[COMPUTE_SDF]["main2"]
        );
        */
        // let group_count = self.scene.texture2.size.map(|x| x.div_ceil(4));
        // self.device.cmd_dispatch(cmd, group_count.w, group_count.h, group_count.d);

        // self.device.cmd_write_timestamp2(cmd, vk::PipelineStageFlags2::ALL_COMMANDS, query_pool, query_pool_statistics::SDF_PASS_TO_VXGI_PASS_QUERY);

        let skybox_subresource_range = vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .level_count(1)
            .layer_count(6);
        let clouds_subresource_range = vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .level_count(1)
            .layer_count(1);
        let skybox_image_barrier = vk::ImageMemoryBarrier2::default()
            .old_layout(vk::ImageLayout::GENERAL)
            .new_layout(vk::ImageLayout::GENERAL)
            .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_queue_family_index(queue_family_index)
            .dst_queue_family_index(queue_family_index)
            .image(self.skybox.skybox_image)
            .subresource_range(skybox_subresource_range);
        let clouds_image_barrier = vk::ImageMemoryBarrier2::default()
            .old_layout(vk::ImageLayout::GENERAL)
            .new_layout(vk::ImageLayout::GENERAL)
            .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_queue_family_index(queue_family_index)
            .dst_queue_family_index(queue_family_index)
            .image(self.skybox.clouds_image)
            .subresource_range(clouds_subresource_range);
        let ambient_clouds_image_barrier = vk::ImageMemoryBarrier2::default()
            .old_layout(vk::ImageLayout::GENERAL)
            .new_layout(vk::ImageLayout::GENERAL)
            .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_queue_family_index(queue_family_index)
            .dst_queue_family_index(queue_family_index)
            .image(self.skybox.ambient_skybox_image)
            .subresource_range(clouds_subresource_range);
        let image_memory_barriers = [skybox_image_barrier, clouds_image_barrier, ambient_clouds_image_barrier];
        let dep = vk::DependencyInfo::default().image_memory_barriers(&image_memory_barriers);
        self.context.device.cmd_pipeline_barrier2(cmd, &dep);

        /*
        self.context.device.cmd_bind_pipeline(
            cmd,
            vk::PipelineBindPoint::COMPUTE,
            self.compute_pipelines[COMPUTE_VXGI]["voxelize"],
        );


        let group_count = self.scene.vxgi_texture.size.map(|x| x.div_ceil(4));
        self.context.device.cmd_dispatch(cmd, group_count.w, group_count.h, group_count.d);

        let full_image_barrier = vk::ImageMemoryBarrier2::default()
            .old_layout(vk::ImageLayout::GENERAL)
            .new_layout(vk::ImageLayout::GENERAL)
            .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_queue_family_index(queue_family_index)
            .dst_queue_family_index(queue_family_index)
            .image(self.scene.vxgi_texture.image)
            .subresource_range(subresource_range);
        let image_memory_barriers = [full_image_barrier];
        let dep = vk::DependencyInfo::default().image_memory_barriers(&image_memory_barriers);
        self.context.device.cmd_pipeline_barrier2(cmd, &dep);

        let mips = self.scene.vxgi_texture.specific_mip_image_views.as_ref().unwrap();

        for mip_index in 0..mips.len() {
            let mip_index = mip_index as u32;
            let previous_mip_level_subresource_range = vk::ImageSubresourceRange::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .base_array_layer(0)
                .layer_count(1)
                .base_mip_level(mip_index)
                .level_count(1);
            let previous_mip_image_memory_barrier = vk::ImageMemoryBarrier2::default()
                .old_layout(vk::ImageLayout::GENERAL)
                .new_layout(vk::ImageLayout::GENERAL)
                .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags2::SHADER_READ)
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .src_queue_family_index(queue_family_index)
                .dst_queue_family_index(queue_family_index)
                .image(self.scene.vxgi_texture.image)
                .subresource_range(previous_mip_level_subresource_range);
            let barriers = [previous_mip_image_memory_barrier];
            let dep = vk::DependencyInfo::default().image_memory_barriers(&barriers);
            self.context.device.cmd_pipeline_barrier2(cmd, &dep);


            
            self.context.device.cmd_bind_pipeline(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.compute_pipelines[COMPUTE_VXGI]["mip_map_downsample"],
            );

            let scaling_factor = 2 << mip_index;

            let group_count = self.scene.vxgi_texture.size.map(|x| (x / scaling_factor).div_ceil(4));

            let pc = [sdf_storage_images_start_index + mip_index, sdf_storage_images_start_index + mip_index + 1];
            self.context.device.cmd_push_constants(cmd, self.context.main_pipeline_layout, vk::ShaderStageFlags::ALL, 0, bytes_of(&pc));

            self.context.device.cmd_dispatch(cmd, group_count.w, group_count.h, group_count.d);
        }
        */

        /*/
        self.context.device.cmd_bind_pipeline(
            cmd,
            vk::PipelineBindPoint::COMPUTE,
            self.compute_pipelines[COMPUTE_LIGHTPROBES]["main2"],
        );


        let group_count = self.scene.texture3.size.map(|x| x.div_ceil(4));
        self.context.device.cmd_dispatch(cmd, group_count.w, group_count.h, group_count.d);
        */
        
        // self.context.device.cmd_bind_pipeline(
        //     cmd,
        //     vk::PipelineBindPoint::COMPUTE,
        //     self.compute_pipelines[COMPUTE_FULLSCREEN]["prepass"],
        // );
        
        // self.context.device.cmd_dispatch(cmd, (size.x/4).div_ceil(8), (size.x/4).div_ceil(8), 1);

        
        let skybox_subresource_range = vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .level_count(1)
            .layer_count(6);
        let clouds_subresource_range = vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .level_count(1)
            .layer_count(1);
        let skybox_image_barrier = vk::ImageMemoryBarrier2::default()
            .old_layout(vk::ImageLayout::GENERAL)
            .new_layout(vk::ImageLayout::GENERAL)
            .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_queue_family_index(queue_family_index)
            .dst_queue_family_index(queue_family_index)
            .image(self.skybox.skybox_image)
            .subresource_range(skybox_subresource_range);
        let clouds_image_barrier = vk::ImageMemoryBarrier2::default()
            .old_layout(vk::ImageLayout::GENERAL)
            .new_layout(vk::ImageLayout::GENERAL)
            .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_queue_family_index(queue_family_index)
            .dst_queue_family_index(queue_family_index)
            .image(self.skybox.clouds_image)
            .subresource_range(clouds_subresource_range);
        let ambient_clouds_image_barrier = vk::ImageMemoryBarrier2::default()
            .old_layout(vk::ImageLayout::GENERAL)
            .new_layout(vk::ImageLayout::GENERAL)
            .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_queue_family_index(queue_family_index)
            .dst_queue_family_index(queue_family_index)
            .image(self.skybox.ambient_skybox_image)
            .subresource_range(clouds_subresource_range);
        let rendered_image_barrier = vk::ImageMemoryBarrier2::default()
            .old_layout(vk::ImageLayout::GENERAL)
            .new_layout(vk::ImageLayout::GENERAL)
            .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE | vk::AccessFlags2::SHADER_STORAGE_READ)
            .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE | vk::AccessFlags2::SHADER_STORAGE_READ)
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_queue_family_index(queue_family_index)
            .dst_queue_family_index(queue_family_index)
            .image(self.render_targets.rendered_image)
            .subresource_range(subresource_range);
        let pre_pass_image_barrier = vk::ImageMemoryBarrier2::default()
            .old_layout(vk::ImageLayout::GENERAL)
            .new_layout(vk::ImageLayout::GENERAL)
            .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE | vk::AccessFlags2::SHADER_STORAGE_READ)
            .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE | vk::AccessFlags2::SHADER_STORAGE_READ)
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_queue_family_index(queue_family_index)
            .dst_queue_family_index(queue_family_index)
            .image(self.render_targets.rendered_pre_pass)
            .subresource_range(subresource_range);
        let depth_image_barrier = vk::ImageMemoryBarrier2::default()
            .old_layout(vk::ImageLayout::UNDEFINED)
            .new_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
            .src_access_mask(vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE)
            .dst_access_mask(vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE)
            .src_stage_mask(vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS)
            .dst_stage_mask(vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS)
            .src_queue_family_index(queue_family_index)
            .dst_queue_family_index(queue_family_index)
            .image(self.render_targets.rendered_depth_image)
            .subresource_range(vk::ImageSubresourceRange::default()
                .aspect_mask(vk::ImageAspectFlags::DEPTH)
                .level_count(1)
                .layer_count(1));
        let image_memory_barriers = [skybox_image_barrier, clouds_image_barrier, rendered_image_barrier, pre_pass_image_barrier, ambient_clouds_image_barrier, depth_image_barrier];
        let dep = vk::DependencyInfo::default().image_memory_barriers(&image_memory_barriers);
        self.context.device.cmd_pipeline_barrier2(cmd, &dep);



        
        // self.context.device.cmd_bind_pipeline(
        //     cmd,
        //     vk::PipelineBindPoint::COMPUTE,
        //     self.compute_pipelines[COMPUTE_FULLSCREEN]["main"],
        // );

        let viewport = vk::Viewport::default().height(size.y as f32).width(size.x as f32).x(0f32).y(0f32).min_depth(0f32).max_depth(1f32);
        let render_area = vk::Rect2D::default().extent(vk::Extent2D::default().width(size.x as u32).height(size.y as u32));

        let color_attachment = vk::RenderingAttachmentInfo::default()
            .clear_value(vk::ClearValue { color: vk::ClearColorValue { float32: [0f32; 4] } })
            .load_op(vk::AttachmentLoadOp::DONT_CARE)
            .store_op(vk::AttachmentStoreOp::STORE)
            .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .image_view(self.render_targets.rendered_image_view);
        let depth_attachment = vk::RenderingAttachmentInfo::default()
            .clear_value(vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth: 1f32, stencil: 0 } })
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::DONT_CARE)
            .image_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
            .image_view(self.render_targets.rendered_depth_image_image_view);
        let color_attachments = [color_attachment];
        let rendering_info = vk::RenderingInfo::default()
            .color_attachments(&color_attachments)
            .depth_attachment(&depth_attachment)
            .layer_count(1)
            .render_area(render_area)
            .view_mask(0);

        self.context.device.cmd_set_viewport(cmd, 0, &[viewport]);
        self.context.device.cmd_set_scissor(cmd, 0, &[render_area]);
        
        self.context.device.cmd_begin_rendering(cmd, &rendering_info);

        // render background skybox and clouds
        self.context.device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, *self.context.graphics_pipelines[RASTERIZED_SKY]);
        self.context.extended_dynamic_state3_device.cmd_set_polygon_mode(cmd, vk::PolygonMode::FILL);
        self.context.device.cmd_draw(cmd, 6, 1, 0, 0);

        
        let polygon_mode = match self.debug_type {
            1 => vk::PolygonMode::LINE,
            2 => vk::PolygonMode::POINT,
            _ => vk::PolygonMode::FILL,
        };

        /*
        // render objs using mesh shaders (passthrough) 
        self.context.device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, *self.graphics_pipelines[RASTERIZED_MS_PASSTHROUGH_SPV]);
        self.extended_dynamic_state3_device.cmd_set_polygon_mode(cmd, if self.wireframe { vk::PolygonMode::LINE } else { vk::PolygonMode::FILL });
        let triangle_count = self.index_count / 3;
        self.context.device.cmd_push_constants(cmd, self.context.main_pipeline_layout, vk::ShaderStageFlags::ALL, 0, bytemuck::bytes_of(&triangle_count));
        self.mesh_shader_device.cmd_draw_mesh_tasks(cmd,  triangle_count.div_ceil(32), 1, 1);
        */

        // render objs (tesselated)
        /*
        self.context.device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, *self.graphics_pipelines[RASTERIZED_MS_TESSELALTION_SPV]);
        self.extended_dynamic_state3_device.cmd_set_polygon_mode(cmd, if self.wireframe { vk::PolygonMode::LINE } else { vk::PolygonMode::FILL });
        let triangle_count = self.index_count / 3;
        self.mesh_shader_device.cmd_draw_mesh_tasks(cmd,  triangle_count, 1, 1);
        */

        // render other objs
        /*
        self.context.device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, *self.graphics_pipelines[RASTERIZED_MS_GENERATED_1_SPV]);
        self.extended_dynamic_state3_device.cmd_set_polygon_mode(cmd, if wireframe { vk::PolygonMode::LINE } else { vk::PolygonMode::FILL });
        for x in -1..1i32 {
            for y in -0..1i32 {
                for z in -1..1i32 {
                    #[derive(Clone, Copy, Pod, Zeroable)]
                    #[repr(C)]
                    struct PushConstantsStuff {
                        chunk_offset: vek::Vec3::<i32>,
                        lod: u32,
                    }
                    
                    let chunk_offset = vek::Vec3::<i32>::new(x, y, z);
                    /*
                    int3 group_offset = (int3)gid + chunk_offset_cs * 8;
                    float3 chunk_offset_ws = (float3)CHUNK_SIZE * group_offset; 
                    float3 chunk_center = (float3)CHUNK_SIZE * group_offset + (float3)CHUNK_SIZE * 0.5; 
                    let lod = floor(clamp(distance(chunk_center, uniforms.position.xyz) / 100, 0, 2));
                    */
                    let lod = 0;
                    let pc = PushConstantsStuff {
                        chunk_offset,
                        lod,
                    };
                    self.context.device.cmd_push_constants(cmd, self.context.main_pipeline_layout, vk::ShaderStageFlags::ALL, 0, bytemuck::bytes_of(&pc));
                    self.mesh_shader_device.cmd_draw_mesh_tasks(cmd,  8, 8, 8);
                }
            }
        }
        */

        // render grass
        /*
        self.context.device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, *self.graphics_pipelines[RASTERIZED_MS_GENERATED_GRASS_SPV]);
        self.extended_dynamic_state3_device.cmd_set_polygon_mode(cmd, if self.wireframe { vk::PolygonMode::LINE } else { vk::PolygonMode::FILL });
        self.mesh_shader_device.cmd_draw_mesh_tasks(cmd,  16, 16, 1);
        */

        for model in self.models.iter_mut() {
            model.compute_matrices();
        }

        
        self.context.extended_dynamic_state3_device.cmd_set_polygon_mode(cmd, polygon_mode);

        // render models
        self.context.device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, *self.context.graphics_pipelines[RASTERIZED]);
        for (_, model) in self.models.iter().enumerate() {
            model.render(cmd, &self.context.device, self.context.main_pipeline_layout);
        }
        
        self.context.device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, *self.context.graphics_pipelines[RASTERIZED_INSTANCED]);
        let model = self.models.last().unwrap();
        
        let mut instances: Vec<vek::Vec3<f32>> = vec![];

        for x in 0..64 {
            for y in 0..64 {
                instances.push(vek::Vec3::new(x as f32 * -2f32, 15f32, -y as f32 * 2f32));
            }
        } 
        model.render_instanced(cmd, &self.context.device, self.context.main_pipeline_layout, &instances, scratch_buffer);
        

        // render chunks
        // self.context.device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, *self.graphics_pipelines[RASTERIZED_MS_CHUNKS]);
        self.context.device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, *self.context.graphics_pipelines[RASTERIZED_CHUNKS]);
        // self.extended_dynamic_state3_device.cmd_set_polygon_mode(cmd, polygon_mode);
        self.terrain.render_all_chunks(&ctx, cmd, scratch_buffer, &self.materials);
    
        self.context.device.cmd_end_rendering(cmd);
        // self.context.device.cmd_end_query(cmd, pipeline_statistics_query_pool, 0);

        // self.context.device.cmd_dispatch(cmd, size.x.div_ceil(8), size.y.div_ceil(8), 1);

        
        // transition rendered image from color attachment to sampled shader read (for bloom passes)
        let rendered_image_barrier = vk::ImageMemoryBarrier2::default()
            .old_layout(vk::ImageLayout::GENERAL)
            .new_layout(vk::ImageLayout::GENERAL)
            .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
            .dst_access_mask(vk::AccessFlags2::MEMORY_READ)
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_queue_family_index(queue_family_index)
            .dst_queue_family_index(queue_family_index)
            .image(self.render_targets.rendered_image)
            .subresource_range(subresource_range);
        let full_passes_bloom = vk::ImageMemoryBarrier2::default()
            .old_layout(vk::ImageLayout::UNDEFINED)
            .new_layout(vk::ImageLayout::GENERAL)
            .src_access_mask(vk::AccessFlags2::NONE)
            .dst_access_mask(vk::AccessFlags2::SHADER_WRITE | vk::AccessFlags2::SHADER_READ)
            .src_stage_mask(vk::PipelineStageFlags2::NONE)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_queue_family_index(queue_family_index)
            .dst_queue_family_index(queue_family_index)
            .image(self.render_targets.bloom_image)
            .subresource_range(vk::ImageSubresourceRange::default().level_count(vk::REMAINING_MIP_LEVELS).layer_count(1).aspect_mask(vk::ImageAspectFlags::COLOR).base_mip_level(0).base_array_layer(0));
        let image_memory_barriers = [rendered_image_barrier, full_passes_bloom];
        let dep = vk::DependencyInfo::default().image_memory_barriers(&image_memory_barriers);
        self.context.device.cmd_pipeline_barrier2(cmd, &dep);   


        let image_memory_barriers = [full_passes_bloom];
        let dep = vk::DependencyInfo::default().image_memory_barriers(&image_memory_barriers);
        self.context.device.cmd_pipeline_barrier2(cmd, &dep);

        
        #[derive(Debug, Clone, Copy, Pod, Zeroable)]
        #[repr(C)]
        struct BloomPushConstantData {
            previous_bloom_size: vek::Vec2<f32>,
            src_sampled_img_idx: u32,
            dst_storage_img_idx: u32,
        }

        
        // self.context.device.cmd_write_timestamp2(cmd, vk::PipelineStageFlags2::ALL_COMMANDS, query_pool, query_pool_statistics::MAIN_FRAME_TO_POST_PROCESS_QUERY);

        // execute bloom downsample passes
        self.context.device.cmd_bind_pipeline(
            cmd,
            vk::PipelineBindPoint::COMPUTE,
            self.context.compute_pipelines[COMPUTE_POST_PROCESS][BLOOM_DOWNSAMPLE_ENTRY_POINT],
        );

        // there is no need to go down to the largest mip since we will be sampling from a smaller mip anyways
        let minimum_upsampling_mip = 2; 

        for mip in 0..(self.render_targets.bloom_mip_image_views.len() as u32-1) {
            // no need to pipeline barrier for the first pass, as we just waited for the render texture image to finish right before this
            if mip > 0 {
                // wait on previous mip level to be done
                let previous_mip_level_subresource_range = vk::ImageSubresourceRange::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .base_array_layer(0)
                    .layer_count(1)
                    .base_mip_level(mip)
                    .level_count(1);
                let previous_mip_image_memory_barrier = vk::ImageMemoryBarrier2::default()
                    .old_layout(vk::ImageLayout::GENERAL)
                    .new_layout(vk::ImageLayout::GENERAL)
                    .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags2::SHADER_READ)
                    .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                    .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                    .src_queue_family_index(queue_family_index)
                    .dst_queue_family_index(queue_family_index)
                    .image(self.render_targets.bloom_image)
                    .subresource_range(previous_mip_level_subresource_range);
                let barriers = [previous_mip_image_memory_barrier];
                let dep = vk::DependencyInfo::default().image_memory_barriers(&barriers);
                self.context.device.cmd_pipeline_barrier2(cmd, &dep);
            }
            
            
            let previous_mip_size = size / (1 << (mip)); // larger mip
            let next_mip_size = size / (1 << (mip+1)); // smaller mip

            let downsample_dispatch_push_constants = BloomPushConstantData {
                previous_bloom_size: previous_mip_size.as_::<f32>(),
                src_sampled_img_idx: if mip == 0 { rendered_image_sampler_index } else { mip + bloom_sampled_images_specific_mip_image_views_start_index },
                dst_storage_img_idx: mip + bloom_storage_images_start_index + 1,
            };

            //log::info!("{:?}", downsample_dispatch_push_constants);

            self.context.device.cmd_push_constants(cmd, self.context.main_pipeline_layout, vk::ShaderStageFlags::ALL, 0, bytemuck::bytes_of(&downsample_dispatch_push_constants));
            self.context.device.cmd_dispatch(cmd, next_mip_size.x.div_ceil(8), next_mip_size.y.div_ceil(8), 1);
        }

        let full_passes_bloom = vk::ImageMemoryBarrier2::default()
            .old_layout(vk::ImageLayout::GENERAL)
            .new_layout(vk::ImageLayout::GENERAL)
            .src_access_mask(vk::AccessFlags2::SHADER_WRITE | vk::AccessFlags2::SHADER_READ)
            .dst_access_mask(vk::AccessFlags2::SHADER_WRITE | vk::AccessFlags2::SHADER_READ)
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_queue_family_index(queue_family_index)
            .dst_queue_family_index(queue_family_index)
            .image(self.render_targets.bloom_image)
            .subresource_range(vk::ImageSubresourceRange::default().level_count(vk::REMAINING_MIP_LEVELS).layer_count(1).aspect_mask(vk::ImageAspectFlags::COLOR).base_mip_level(0).base_array_layer(0));
        let image_memory_barriers = [full_passes_bloom];
        let dep = vk::DependencyInfo::default().image_memory_barriers(&image_memory_barriers);
        self.context.device.cmd_pipeline_barrier2(cmd, &dep);

        // execute bloom upsample passes
        self.context.device.cmd_bind_pipeline(
            cmd,
            vk::PipelineBindPoint::COMPUTE,
            self.context.compute_pipelines[COMPUTE_POST_PROCESS][BLOOM_UPSAMPLE_ENTRY_POINT],
        );

        for mip in (minimum_upsampling_mip..(self.render_targets.bloom_mip_image_views.len() as u32 - 1)).rev() {
            // no need to pipeline barrier for the very first pass (we did a full pipeline barrier for the entire bloom image right before this)
            if mip != self.render_targets.bloom_mip_image_views.len() as u32 - 2 {
                // wait on previous mip level to be done
                let previous_mip_level_subresource_range = vk::ImageSubresourceRange::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .base_array_layer(0)
                    .layer_count(1)
                    .base_mip_level(mip+1)
                    .level_count(1);
                let previous_mip_image_memory_barrier = vk::ImageMemoryBarrier2::default()
                    .old_layout(vk::ImageLayout::GENERAL)
                    .new_layout(vk::ImageLayout::GENERAL)
                    .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags2::SHADER_READ)
                    .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                    .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                    .src_queue_family_index(queue_family_index)
                    .dst_queue_family_index(queue_family_index)
                    .image(self.render_targets.bloom_image)
                    .subresource_range(previous_mip_level_subresource_range);
                let barriers = [previous_mip_image_memory_barrier];
                let dep = vk::DependencyInfo::default().image_memory_barriers(&barriers);
                self.context.device.cmd_pipeline_barrier2(cmd, &dep);
            }
            
            
            let previous_mip_size = size / (1 << (mip+1)); // smaller mip
            let next_mip_size = size / (1 << (mip)); // larger mip

            let upsample_dispatch_push_constants = BloomPushConstantData {
                previous_bloom_size: previous_mip_size.as_::<f32>(),
                src_sampled_img_idx: mip + bloom_sampled_images_specific_mip_image_views_start_index + 1,
                dst_storage_img_idx: mip + bloom_storage_images_start_index,
            };

            //log::info!("{:?}", upsample_dispatch_push_constants);

            self.context.device.cmd_push_constants(cmd, self.context.main_pipeline_layout, vk::ShaderStageFlags::ALL, 0, bytemuck::bytes_of(&upsample_dispatch_push_constants));
            self.context.device.cmd_dispatch(cmd, next_mip_size.x.div_ceil(8), next_mip_size.y.div_ceil(8), 1);
        }

        let entire_bloom_image = vk::ImageMemoryBarrier2::default()
            .old_layout(vk::ImageLayout::GENERAL)
            .new_layout(vk::ImageLayout::GENERAL)
            .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags2::SHADER_READ)
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_queue_family_index(queue_family_index)
            .dst_queue_family_index(queue_family_index)
            .image(self.render_targets.bloom_image)
            .subresource_range(vk::ImageSubresourceRange::default().level_count(vk::REMAINING_MIP_LEVELS).layer_count(1).aspect_mask(vk::ImageAspectFlags::COLOR).base_mip_level(0).base_array_layer(0));
        let swapchain_image_undefined_to_blit_dst_layout_transition = vk::ImageMemoryBarrier2::default()
            .old_layout(vk::ImageLayout::UNDEFINED)
            .new_layout(vk::ImageLayout::GENERAL)
            .src_access_mask(vk::AccessFlags2::NONE)
            .dst_access_mask(vk::AccessFlags2::SHADER_WRITE)
            .src_stage_mask(vk::PipelineStageFlags2::NONE)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_queue_family_index(queue_family_index)
            .dst_queue_family_index(queue_family_index)
            .image(swapchain_image)
            .subresource_range(subresource_range);
        let image_memory_barriers = [entire_bloom_image, swapchain_image_undefined_to_blit_dst_layout_transition];
        let dep = vk::DependencyInfo::default().image_memory_barriers(&image_memory_barriers);
        self.context.device.cmd_pipeline_barrier2(cmd, &dep);     

        self.context.device.cmd_bind_pipeline(
            cmd,
            vk::PipelineBindPoint::COMPUTE,
            self.context.compute_pipelines[COMPUTE_POST_PROCESS][WRITE_SWAPCHAIN_IMAGE_ENTRY_POINT],
        );

        // have to re-push the constants since the bloom passes have their own constants
        self.context.device.cmd_push_constants(
            cmd,
            self.context.main_pipeline_layout,
            vk::ShaderStageFlags::ALL,
            0,
            bytes_of(&push_constants)
        );

        // have to re-push the constants since the bloom passes have their own constants
        self.context.device.cmd_push_constants(
            cmd,
            self.context.main_pipeline_layout,
            vk::ShaderStageFlags::ALL,
            0,
            bytes_of(&push_constants)
        );

        self.context.device.cmd_dispatch(cmd, window_size_no_downscale.x.div_ceil(8), window_size_no_downscale.y.div_ceil(8), 1);
        
        let blit_dst_to_present_layout_transition = vk::ImageMemoryBarrier2::default()
            .old_layout(vk::ImageLayout::GENERAL)
            .new_layout(vk::ImageLayout::PRESENT_SRC_KHR)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .dst_access_mask(vk::AccessFlags2::NONE)
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .dst_stage_mask(vk::PipelineStageFlags2::NONE)
            .src_queue_family_index(queue_family_index)
            .dst_queue_family_index(queue_family_index)
            .image(swapchain_image)
            .subresource_range(subresource_range);

        let image_memory_barriers = [blit_dst_to_present_layout_transition];
        let dep = vk::DependencyInfo::default().image_memory_barriers(&image_memory_barriers);
        self.context.device.cmd_pipeline_barrier2(cmd, &dep);

        
        // self.context.device.cmd_write_timestamp2(cmd, vk::PipelineStageFlags2::ALL_COMMANDS, query_pool, query_pool_statistics::ENTIRE_FRAME_QUERY_FINISH);
        self.context.device.end_command_buffer(cmd).unwrap();
        let now = Instant::now();
        self.last_frame_cpu_cmd_record_duration = now - cpu_cmd_record_start;



        let blit_dst_to_present_layout_transition = vk::ImageMemoryBarrier2::default()
            .old_layout(vk::ImageLayout::UNDEFINED)
            .new_layout(vk::ImageLayout::PRESENT_SRC_KHR)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .dst_access_mask(vk::AccessFlags2::NONE)
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .dst_stage_mask(vk::PipelineStageFlags2::NONE)
            .src_queue_family_index(self.context.queue_family_index)
            .dst_queue_family_index(self.context.queue_family_index)
            .image(swapchain_image)
            .subresource_range(subresource_range);

        let image_memory_barriers = [blit_dst_to_present_layout_transition];
        let dep = vk::DependencyInfo::default().image_memory_barriers(&image_memory_barriers);
        self.context.device.cmd_pipeline_barrier2(cmd, &dep);
        
        // self.context.device.cmd_write_timestamp2(cmd, vk::PipelineStageFlags2::ALL_COMMANDS, query_pool, query_pool_statistics::ENTIRE_FRAME_QUERY_FINISH);
        // self.context.device.end_command_buffer(cmd).unwrap();
        // let now = Instant::now();
        // self.last_frame_cpu_cmd_record_duration = now - cpu_cmd_record_start;


        let suboptimal = self.context.present(crate::context::SwapchainPresentInfo {
            render_finished_semaphore,
            per_frame_data,
            acquired_swapchain_image_index,
            frame_in_flight_index,
        }, &mut self.frame_count);

        if suboptimal { 
            self.recreate_swapchain();
        }
    }


    /*
    pub unsafe fn render(&mut self, delta: f32, elapsed: f32) {
        let mut ctx = GraphicsContext {
            device: &self.device,
            pool: self.pool,
            queue: self.queue,
            queue_family_index: self.queue_family_index,
            mesh_shader_device: &self.mesh_shader_device,
            extended_dynamic_state3_device: &self.extended_dynamic_state3_device,
            acceleration_structure_device: &self.acceleration_structure_device,
            host_image_copy_device: &self.host_image_copy_device,
            allocator: &mut self.allocator,
            debug_marker: &self.debug_marker,
            main_descriptor_set_layout: self.main_descriptor_set_layout,
            main_pipeline_layout: self.main_pipeline_layout,
            descriptor_pool: self.descriptor_pool,
        };

        let mut dynamic_instances = Vec::<vk::AccelerationStructureInstanceKHR>::new();

        // update dynamic instances for TLAS
        // self.dynamic_instances.clear();
        // let mut models_metadata_buffer_write =  Vec::<GpuModelMetadata>::new();
        for model in self.models.iter() {
            dynamic_instances.push(model.instance);
            /*
            models_metadata_buffer_write.push(GpuModelMetadata {
                material_base_index: self.materials[model.material_index as usize].base_index,
                storage_buffers_base_index: model.base_index,
            });
            */
        }

        // for chunk in self.multiple_chunks.chunks.values().filter_map(|x| x.as_ref()) {
            // dynamic_instances.push(chunk.instance);
            /*
            models_metadata_buffer_write.push(GpuModelMetadata {
                material_base_index: self.materials[0].base_index,
                storage_buffers_base_index: 0,
            });
            */
        // }



        // update models metadata buffer
        //self.device.cmd_update_buffer(cmd, self.models_buffer.buffer, 0, cast_slice(models_metadata_buffer_write.as_slice()));


    
        let subresource_range = vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .level_count(1)
            .layer_count(1);

        if self.recompiler.recompiling {
            dbgtext_writeln!(&mut self.debug_text, "SHADERS RECOMPILING ...");
        } else {
            if self.recompiler.errored {
                dbgtext_writeln!(&mut self.debug_text, "SHADER COMPILATION ERROR CHECK LOGS");
            
            } else {
                dbgtext_writeln!(&mut self.debug_text, "COMPILED SHADERS IN {:.2}s", self.recompiler.last_time_taken);
            }
        }

        dbgtext_writeln!(&mut self.debug_text, "CPU delta: {:.2}ms", delta*1000f32);
        dbgtext_writeln!(&mut self.debug_text, "CPU command buffer record duration: {:.2}ms", self.last_frame_cpu_cmd_record_duration.as_micros() as f32 / 1000.0f32);
        dbgtext_writeln!(&mut self.debug_text, "CPU fence wait duration: {:.2}ms", (post_wait_for_fence - pre_wait_for_fence).as_micros() as f32 / 1000.0f32);
        dbgtext_writeln!(&mut self.debug_text, "CPU fence acquire swapchain duration: {:.2}ms", (post_acquire_swapchain - pre_acquire_swapchain).as_micros() as f32 / 1000.0f32);

        self.stats.add_to_debug_text(&mut self. debug_text);

        dbgtext_writeln!(&mut self.debug_text, "pos: {:.2}", self.movement.position);
        dbgtext_writeln!(&mut self.debug_text, "debug type: {}", self.debug_type);
        dbgtext_writeln!(&mut self.debug_text, "click type: {}", self.click_type);
        dbgtext_writeln!(&mut self.debug_text, "toggles bitmask: {:#032b}", self.toggles_bitmask);
        dbgtext_writeln!(&mut self.debug_text, "wireframe: {}", self.wireframe);
        dbgtext_writeln!(&mut self.debug_text, "updating frustum: {}", self.movement.update_frustum);

        let report = ctx.allocator.lock().unwrap().generate_report();
        let reserved_bytes = ByteSize::b(report.total_reserved_bytes).display().iec();
        let allocated_bytes = ByteSize::b(report.total_reserved_bytes).display().iec();
        dbgtext_writeln!(&mut self.debug_text, "reserved bytes: {}", reserved_bytes);
        dbgtext_writeln!(&mut self.debug_text, "allocated bytes: {}", allocated_bytes);

        let terrain_stats = self.terrain.stats();

        dbgtext_writeln!(&mut self.debug_text, "chunks: {}", terrain_stats.num_chunks);
        dbgtext_writeln!(&mut self.debug_text, "nodes: {}", terrain_stats.num_nodes);
        dbgtext_writeln!(&mut self.debug_text, "requested: {}", terrain_stats.num_chunks_requested);
        dbgtext_writeln!(&mut self.debug_text, "to remove: {}", terrain_stats.num_chunks_to_remove);

        dbgtext_writeln!(&mut self.debug_text, "vertex: {}", terrain_stats.persistent_renderer_stats.vertices_sub_buffer_allocator_stats);
        dbgtext_writeln!(&mut self.debug_text, "index: {}", terrain_stats.persistent_renderer_stats.indices_sub_buffer_allocator_stats);


        /*
        dbgtext_writeln!(&mut self.debug_text, "chunks in use: {}", self.scene.chunks.iter().filter(|x| x.used).count());
        dbgtext_writeln!(&mut self.debug_text, "total primitives: {}", self.scene.primitive_flat_list.len());
        dbgtext_writeln!(&mut self.debug_text, "total BVH nodes: {}", self.scene.bvh.nodes.len());
        dbgtext_writeln!(&mut self.debug_text, "max BVH depth: {}", if self.scene.bvh.nodes.is_empty() { 0 } else { self.scene.bvh.depth(0) });
        */


        /*
        if self.args.readback_performance_queries {
            let readback_buffer_readback_barrier = vk::BufferMemoryBarrier2::default()
                .buffer(readback_buffer.buffer)
                .src_access_mask(vk::AccessFlags2::MEMORY_WRITE | vk::AccessFlags2::MEMORY_READ)
                .dst_access_mask(vk::AccessFlags2::MEMORY_WRITE | vk::AccessFlags2::MEMORY_READ)
                .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .src_queue_family_index(self.queue_family_index)
                .dst_queue_family_index(self.queue_family_index)
                .size(vk::WHOLE_SIZE);
            let buffer_memory_barriers = [readback_buffer_readback_barrier];
            let dep = vk::DependencyInfo::default().buffer_memory_barriers(&buffer_memory_barriers);
            self.device.cmd_pipeline_barrier2(cmd, &dep);

            let data = readback_buffer.allocation.mapped_slice_mut().unwrap();
            let readback_debug_buffer_data = cast_slice::<u8, u32>(data); 

            
            const MS_IN_SECOND: f64 = 1000f64;
            const MILLION: f64 = 1_000_000f64;
            
            let million_sdf_calls = readback_debug_buffer_data[0] as f64 / MILLION;
            dbgtext_writeln!(&mut self.debug_text, "SDF calls (millions): {:.2}", million_sdf_calls);
            
            let million_traced_rays = readback_debug_buffer_data[1] as f64 / MILLION;
            dbgtext_writeln!(&mut self.debug_text, "rays traced (millions): {:.2}", million_traced_rays);

            dbgtext_writeln!(&mut self.debug_text, "million rays per second: {:.2}", (million_traced_rays / (self.stats.get_compute_region_duration_in_ms()) * MS_IN_SECOND));

            let million_bvh_primitive_sdf_calls = readback_debug_buffer_data[2] as f64 / MILLION;
            let million_bvh_inner_loop_calls = readback_debug_buffer_data[3] as f64 / MILLION;
            
            dbgtext_writeln!(&mut self.debug_text, "million BVH primitive SDF calls: {:.2}", million_bvh_primitive_sdf_calls);
            dbgtext_writeln!(&mut self.debug_text, "million BVH inner-loop calls: {:.2}", million_bvh_inner_loop_calls);
            
            

            // clear data for next frame
            data.fill(0);
        }
        */

        
        self.debug_text.update_debug_text(&ctx.device, cmd);        

        let gpu_material_data = self.materials.iter().map(|x| GpuMaterialInfo::from_material(x)).collect::<Vec<_>>();
        buffer::write_with_scratch_buffer(&ctx, cmd, scratch_buffer, cast_slice(&gpu_material_data), self.materials_buffer.buffer, 0);

        ray_tracing::rebuild_tlas(dynamic_instances.iter().cloned(), &self.tlas, &mut ctx, cmd, scratch_buffer);

        // self.scene.update(elapsed);
        // scene::rebuild_gpu_scene(&mut self.scene, cmd, scratch_buffer, &mut ctx, self.movement.position);

        // bind the descriptor set for subsequent pipelines
        self.device.cmd_bind_descriptor_sets(
            cmd,
            vk::PipelineBindPoint::COMPUTE,
            self.main_pipeline_layout,
            0,
            &[main_descriptor_set],
            &[],
        );
        self.device.cmd_bind_descriptor_sets(
            cmd,
            vk::PipelineBindPoint::GRAPHICS,
            self.main_pipeline_layout,
            0,
            &[main_descriptor_set],
            &[],
        );

        let size = self.window.inner_size();
        let window_size_no_downscale = vek::Vec2::<u32>::new(size.width, size.height);
        let size = vek::Vec2::<u32>::new(size.width, size.height) / self.args.downscale_factor;

        let size_f32 = size.map(|x| x as f32);

        

        let uniform_per_frame_data = pipeline::PerFrameUniformData {
            view_matrix: self.movement.view_matrix,
            projection_matrix: self.movement.proj_matrix,
            view_projection_matrix: self.movement.proj_matrix * self.movement.view_matrix,
            inv_view_matrix: self.movement.view_matrix.inverted(),
            inv_projection_matrix: self.movement.proj_matrix.inverted(),
            screen_resolution: size_f32,
            position: self.movement.position.with_w(0f32),
            forward: self.movement.forward().with_w(0f32),
            
            sun: self.sun.normalized().with_w(0f32),
            camera_frustum_planes: self.movement.camera_frustum_planes,
            debug_type: self.debug_type,
            time: elapsed,
            toggles_bitmask: self.toggles_bitmask,

            frame_count: self.frame_count,

            _padding: Default::default(),
            _padding2: Default::default(),
            
        };

        self.device.cmd_update_buffer(cmd, self.uniform_buffer.buffer, 0, bytes_of(&uniform_per_frame_data));

        let push_constants = pipeline::PostProcessPushConstants {
            bloom_sampled_images_entire_bloom_image_view_start: bloom_sampled_images_entire_bloom_image_index,
        };

        self.device.cmd_push_constants(
            cmd,
            self.main_pipeline_layout,
            vk::ShaderStageFlags::ALL,
            0,
            bytes_of(&push_constants)
        );


        let uniform_buffer_barrier = vk::BufferMemoryBarrier2::default()
            .buffer(self.uniform_buffer.buffer)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::MEMORY_WRITE)
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_queue_family_index(self.queue_family_index)
            .dst_queue_family_index(self.queue_family_index)
            .size(vk::WHOLE_SIZE);
        let debug_text_buffer_barrier = vk::BufferMemoryBarrier2::default()
            .buffer(self.debug_text.buffer.buffer)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::MEMORY_WRITE)
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_queue_family_index(self.queue_family_index)
            .dst_queue_family_index(self.queue_family_index)
            .size(vk::WHOLE_SIZE);
        let materials_gpu_buffer_barrier = vk::BufferMemoryBarrier2::default()
            .buffer(self.materials_buffer.buffer)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::MEMORY_WRITE)
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_queue_family_index(self.queue_family_index)
            .dst_queue_family_index(self.queue_family_index)
            .size(vk::WHOLE_SIZE);
        /*
        let gpu_packed_aabbs_buffer = vk::BufferMemoryBarrier2::default()
            .buffer(self.scene.gpu_packed_aabbs_buffer.buffer)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::MEMORY_WRITE)
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_queue_family_index(self.queue_family_index)
            .dst_queue_family_index(self.queue_family_index)
            .size(vk::WHOLE_SIZE);
        let primitive_flat_buffer_barrier = vk::BufferMemoryBarrier2::default()
            .buffer(self.scene.primitive_flat_buffer.buffer)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::MEMORY_WRITE)
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_queue_family_index(self.queue_family_index)
            .dst_queue_family_index(self.queue_family_index)
            .size(vk::WHOLE_SIZE);
        let inv_transform_buffer_barrier = vk::BufferMemoryBarrier2::default()
            .buffer(self.scene.inverse_transforms_buffer.buffer)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::MEMORY_WRITE)
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_queue_family_index(self.queue_family_index)
            .dst_queue_family_index(self.queue_family_index)
            .size(vk::WHOLE_SIZE);
        let chunk_buffer_lookup_barrier = vk::BufferMemoryBarrier2::default()
            .buffer(self.scene.chunk_buffer_lookup.buffer)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::MEMORY_WRITE)
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_queue_family_index(self.queue_family_index)
            .dst_queue_family_index(self.queue_family_index)
            .size(vk::WHOLE_SIZE);
        let bvh_buffer_barrier = vk::BufferMemoryBarrier2::default()
            .buffer(self.scene.bvh_nodes_buffer.buffer)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::MEMORY_WRITE)
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_queue_family_index(self.queue_family_index)
            .dst_queue_family_index(self.queue_family_index)
            .size(vk::WHOLE_SIZE);
        let bvh_indices_lookup_buffer_barrier = vk::BufferMemoryBarrier2::default()
            .buffer(self.scene.bvh_primitive_indices_lookup_buffer.buffer)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::MEMORY_WRITE)
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_queue_family_index(self.queue_family_index)
            .dst_queue_family_index(self.queue_family_index)
            .size(vk::WHOLE_SIZE);
        */

        let counters_of_various_types_buffer_barrier = vk::BufferMemoryBarrier2::default()
            .buffer(self.counters_of_various_types.buffer)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::MEMORY_WRITE)
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_queue_family_index(self.queue_family_index)
            .dst_queue_family_index(self.queue_family_index)
            .size(vk::WHOLE_SIZE);
        let buffer_memory_barriers = [
            uniform_buffer_barrier,
            debug_text_buffer_barrier,
            materials_gpu_buffer_barrier,
            counters_of_various_types_buffer_barrier,
            /*
            gpu_packed_aabbs_buffer,
            bvh_buffer_barrier,
            bvh_indices_lookup_buffer_barrier,
            primitive_flat_buffer_barrier,
            inv_transform_buffer_barrier,
            chunk_buffer_lookup_barrier,
            */
        ];


        let image_memory_barriers = [];
        let dep = vk::DependencyInfo::default().buffer_memory_barriers(&buffer_memory_barriers).image_memory_barriers(&image_memory_barriers);
        self.device.cmd_pipeline_barrier2(cmd, &dep);

        
        self.terrain.stuff(self.movement.position);
        self.terrain.frame(&mut ctx, scratch_buffer, cmd, chunk_generation, &self.compute_pipelines);

        // self.device.cmd_write_timestamp2(cmd, vk::PipelineStageFlags2::ALL_COMMANDS, query_pool, query_pool_statistics::ENTIRE_FRAME_QUERY_START);
        
        
        self.device.cmd_bind_pipeline(
            cmd,
            vk::PipelineBindPoint::COMPUTE,
            self.compute_pipelines[COMPUTE_SKY][WRITE_CLOUDS_ENTRY_POINT],
        );

        self.device.cmd_dispatch(cmd, skybox::CLOUDS_RESOLUTION.div_ceil(8), skybox::CLOUDS_RESOLUTION.div_ceil(8), 1);

        self.device.cmd_bind_pipeline(
            cmd,
            vk::PipelineBindPoint::COMPUTE,
            self.compute_pipelines[COMPUTE_SKY][WRITE_SKYBOX_ENTRY_POINT]
        );

        self.device.cmd_dispatch(cmd, skybox::SKYBOX_RESOLUTION.div_ceil(8), skybox::SKYBOX_RESOLUTION.div_ceil(8), 6);
        
        // self.device.cmd_write_timestamp2(cmd, vk::PipelineStageFlags2::ALL_COMMANDS, query_pool, query_pool_statistics::SKYBOX_PASS_TO_SDF_PASS_QUERY);
        /*
        scene::dispatch_compute_chunk_sdf(
            self.frame_count,
            &mut self.scene.chunks,
            cmd,
            self.compute_pipelines[COMPUTE_SDF]["compute_chunk_sdf"],
            &ctx
        );
        */

        let skybox_subresource_range = vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .level_count(1)
            .layer_count(6);
        let clouds_subresource_range = vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .level_count(1)
            .layer_count(1);
        let skybox_image_barrier = vk::ImageMemoryBarrier2::default()
            .old_layout(vk::ImageLayout::GENERAL)
            .new_layout(vk::ImageLayout::GENERAL)
            .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_queue_family_index(self.queue_family_index)
            .dst_queue_family_index(self.queue_family_index)
            .image(self.skybox.skybox_image)
            .subresource_range(skybox_subresource_range);
        let clouds_image_barrier = vk::ImageMemoryBarrier2::default()
            .old_layout(vk::ImageLayout::GENERAL)
            .new_layout(vk::ImageLayout::GENERAL)
            .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_queue_family_index(self.queue_family_index)
            .dst_queue_family_index(self.queue_family_index)
            .image(self.skybox.clouds_image)
            .subresource_range(clouds_subresource_range);
        let image_memory_barriers = [skybox_image_barrier, clouds_image_barrier];
        let dep = vk::DependencyInfo::default().image_memory_barriers(&image_memory_barriers);
        self.device.cmd_pipeline_barrier2(cmd, &dep);

        self.device.cmd_bind_pipeline(
            cmd,
            vk::PipelineBindPoint::COMPUTE,
            self.compute_pipelines[COMPUTE_SKY][BLUR_AMBIENT_SKYBOX_ENTRY_POINT]
        );

        self.device.cmd_dispatch(cmd, skybox::AMBIENT_SKYBOX_RESOLUTION, skybox::AMBIENT_SKYBOX_RESOLUTION, 6);
        

        self.device.cmd_dispatch(cmd, skybox::AMBIENT_SKYBOX_RESOLUTION.div_ceil(8), skybox::AMBIENT_SKYBOX_RESOLUTION.div_ceil(8), 6);

        let left = self.input.get_button(Button::Mouse(MouseButton::Left)).pressed();
        if left {
            self.terrain.edit(self.movement.position + self.movement.forward());
        }
        // let right = self.input.get_button(Button::Mouse(MouseButton::Right)).pressed();
        
        /*
        if  left {
            let pos = self.movement.position + self.movement.forward() * 5f32;

            // let rot = crate::utils::look_at(self.movement.position, self.movement.position + self.movement.forward().with_y(0f32));
            let rot = vek::Quaternion::<f32>::identity();
            let prim = self.scene.create_primitive(
                pos,
                rot,
                1f32,
                self.click_type,
            );     
            let transform = &self.scene.transforms[self.scene.primitive_flat_list[prim as usize].transform_index as usize];

            for chunk_position in scene::compute_chunks_overlap_with_transform(&transform) {
                if let Some(idx) = self.scene.chunk_positions_to_indices.get(&chunk_position) {
                    // make it super extra stale to force a refresh
                    self.scene.chunks[*idx as usize].last_frame_refreshed = 0;
                }
            }
        }
        */
        /*
        if right {
            let pos = glam::Vec3A::from_array(self.movement.position.into_array());
            let dir = glam::Vec3A::from_array(self.movement.forward().into_array());
            
            let ray = obvhs::ray::Ray::new_inf(pos, dir);            

            // Traverse the BVH, finding the closest hit.
            let mut ray_hit = obvhs::ray::RayHit::none();
            if self.scene.bvh.ray_traverse(ray, &mut ray_hit, |ray, id| {
                // FIXME: since we do not have a CPU representation of the SDFs, this might be tricky. hm.
                // we could also just, do all physics and collision related things on the GPU
                return 0f32
            }) {
                let primitive = self.scene.bvh.primitive_indices[ray_hit.primitive_id as usize] as usize;
                let removed_primitive = self.scene.primitive_flat_list.remove(primitive);

                let transform = &self.scene.transforms[removed_primitive.transform_index as usize];

                for chunk_position in scene::compute_chunks_overlap_with_transform(&transform) {
                    if let Some(idx) = self.scene.chunk_positions_to_indices.get(&chunk_position) {
                        // make it super extra stale to force a refresh
                        self.scene.chunks[*idx as usize].last_frame_refreshed = 0;
                    }
                }
            }
        }
        */

        /*
        self.device.cmd_bind_pipeline(
            cmd,
            vk::PipelineBindPoint::COMPUTE,
            self.compute_pipelines[COMPUTE_SDF]["main2"]
        );
        */
        // let group_count = self.scene.texture2.size.map(|x| x.div_ceil(4));
        // self.device.cmd_dispatch(cmd, group_count.w, group_count.h, group_count.d);

        // self.device.cmd_write_timestamp2(cmd, vk::PipelineStageFlags2::ALL_COMMANDS, query_pool, query_pool_statistics::SDF_PASS_TO_VXGI_PASS_QUERY);

        let skybox_subresource_range = vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .level_count(1)
            .layer_count(6);
        let clouds_subresource_range = vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .level_count(1)
            .layer_count(1);
        let skybox_image_barrier = vk::ImageMemoryBarrier2::default()
            .old_layout(vk::ImageLayout::GENERAL)
            .new_layout(vk::ImageLayout::GENERAL)
            .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_queue_family_index(self.queue_family_index)
            .dst_queue_family_index(self.queue_family_index)
            .image(self.skybox.skybox_image)
            .subresource_range(skybox_subresource_range);
        let clouds_image_barrier = vk::ImageMemoryBarrier2::default()
            .old_layout(vk::ImageLayout::GENERAL)
            .new_layout(vk::ImageLayout::GENERAL)
            .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_queue_family_index(self.queue_family_index)
            .dst_queue_family_index(self.queue_family_index)
            .image(self.skybox.clouds_image)
            .subresource_range(clouds_subresource_range);
        let ambient_clouds_image_barrier = vk::ImageMemoryBarrier2::default()
            .old_layout(vk::ImageLayout::GENERAL)
            .new_layout(vk::ImageLayout::GENERAL)
            .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_queue_family_index(self.queue_family_index)
            .dst_queue_family_index(self.queue_family_index)
            .image(self.skybox.ambient_skybox_image)
            .subresource_range(clouds_subresource_range);
        let image_memory_barriers = [skybox_image_barrier, clouds_image_barrier, ambient_clouds_image_barrier];
        let dep = vk::DependencyInfo::default().image_memory_barriers(&image_memory_barriers);
        self.device.cmd_pipeline_barrier2(cmd, &dep);

        /*
        self.device.cmd_bind_pipeline(
            cmd,
            vk::PipelineBindPoint::COMPUTE,
            self.compute_pipelines[COMPUTE_VXGI]["voxelize"],
        );


        let group_count = self.scene.vxgi_texture.size.map(|x| x.div_ceil(4));
        self.device.cmd_dispatch(cmd, group_count.w, group_count.h, group_count.d);

        let full_image_barrier = vk::ImageMemoryBarrier2::default()
            .old_layout(vk::ImageLayout::GENERAL)
            .new_layout(vk::ImageLayout::GENERAL)
            .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_queue_family_index(self.queue_family_index)
            .dst_queue_family_index(self.queue_family_index)
            .image(self.scene.vxgi_texture.image)
            .subresource_range(subresource_range);
        let image_memory_barriers = [full_image_barrier];
        let dep = vk::DependencyInfo::default().image_memory_barriers(&image_memory_barriers);
        self.device.cmd_pipeline_barrier2(cmd, &dep);

        let mips = self.scene.vxgi_texture.specific_mip_image_views.as_ref().unwrap();

        for mip_index in 0..mips.len() {
            let mip_index = mip_index as u32;
            let previous_mip_level_subresource_range = vk::ImageSubresourceRange::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .base_array_layer(0)
                .layer_count(1)
                .base_mip_level(mip_index)
                .level_count(1);
            let previous_mip_image_memory_barrier = vk::ImageMemoryBarrier2::default()
                .old_layout(vk::ImageLayout::GENERAL)
                .new_layout(vk::ImageLayout::GENERAL)
                .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags2::SHADER_READ)
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .src_queue_family_index(self.queue_family_index)
                .dst_queue_family_index(self.queue_family_index)
                .image(self.scene.vxgi_texture.image)
                .subresource_range(previous_mip_level_subresource_range);
            let barriers = [previous_mip_image_memory_barrier];
            let dep = vk::DependencyInfo::default().image_memory_barriers(&barriers);
            self.device.cmd_pipeline_barrier2(cmd, &dep);


            
            self.device.cmd_bind_pipeline(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.compute_pipelines[COMPUTE_VXGI]["mip_map_downsample"],
            );

            let scaling_factor = 2 << mip_index;

            let group_count = self.scene.vxgi_texture.size.map(|x| (x / scaling_factor).div_ceil(4));

            let pc = [sdf_storage_images_start_index + mip_index, sdf_storage_images_start_index + mip_index + 1];
            self.device.cmd_push_constants(cmd, self.main_pipeline_layout, vk::ShaderStageFlags::ALL, 0, bytes_of(&pc));

            self.device.cmd_dispatch(cmd, group_count.w, group_count.h, group_count.d);
        }
        */

        /*/
        self.device.cmd_bind_pipeline(
            cmd,
            vk::PipelineBindPoint::COMPUTE,
            self.compute_pipelines[COMPUTE_LIGHTPROBES]["main2"],
        );


        let group_count = self.scene.texture3.size.map(|x| x.div_ceil(4));
        self.device.cmd_dispatch(cmd, group_count.w, group_count.h, group_count.d);
        */
        
        // self.device.cmd_bind_pipeline(
        //     cmd,
        //     vk::PipelineBindPoint::COMPUTE,
        //     self.compute_pipelines[COMPUTE_FULLSCREEN]["prepass"],
        // );
        
        // self.device.cmd_dispatch(cmd, (size.x/4).div_ceil(8), (size.x/4).div_ceil(8), 1);

        
        let skybox_subresource_range = vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .level_count(1)
            .layer_count(6);
        let clouds_subresource_range = vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .level_count(1)
            .layer_count(1);
        let skybox_image_barrier = vk::ImageMemoryBarrier2::default()
            .old_layout(vk::ImageLayout::GENERAL)
            .new_layout(vk::ImageLayout::GENERAL)
            .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_queue_family_index(self.queue_family_index)
            .dst_queue_family_index(self.queue_family_index)
            .image(self.skybox.skybox_image)
            .subresource_range(skybox_subresource_range);
        let clouds_image_barrier = vk::ImageMemoryBarrier2::default()
            .old_layout(vk::ImageLayout::GENERAL)
            .new_layout(vk::ImageLayout::GENERAL)
            .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_queue_family_index(self.queue_family_index)
            .dst_queue_family_index(self.queue_family_index)
            .image(self.skybox.clouds_image)
            .subresource_range(clouds_subresource_range);
        let ambient_clouds_image_barrier = vk::ImageMemoryBarrier2::default()
            .old_layout(vk::ImageLayout::GENERAL)
            .new_layout(vk::ImageLayout::GENERAL)
            .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_queue_family_index(self.queue_family_index)
            .dst_queue_family_index(self.queue_family_index)
            .image(self.skybox.ambient_skybox_image)
            .subresource_range(clouds_subresource_range);
        let rendered_image_barrier = vk::ImageMemoryBarrier2::default()
            .old_layout(vk::ImageLayout::GENERAL)
            .new_layout(vk::ImageLayout::GENERAL)
            .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE | vk::AccessFlags2::SHADER_STORAGE_READ)
            .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE | vk::AccessFlags2::SHADER_STORAGE_READ)
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_queue_family_index(self.queue_family_index)
            .dst_queue_family_index(self.queue_family_index)
            .image(render_targets.rendered_image)
            .subresource_range(subresource_range);
        let pre_pass_image_barrier = vk::ImageMemoryBarrier2::default()
            .old_layout(vk::ImageLayout::GENERAL)
            .new_layout(vk::ImageLayout::GENERAL)
            .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE | vk::AccessFlags2::SHADER_STORAGE_READ)
            .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE | vk::AccessFlags2::SHADER_STORAGE_READ)
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_queue_family_index(self.queue_family_index)
            .dst_queue_family_index(self.queue_family_index)
            .image(render_targets.rendered_pre_pass)
            .subresource_range(subresource_range);
        let depth_image_barrier = vk::ImageMemoryBarrier2::default()
            .old_layout(vk::ImageLayout::UNDEFINED)
            .new_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
            .src_access_mask(vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE)
            .dst_access_mask(vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE)
            .src_stage_mask(vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS)
            .dst_stage_mask(vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS)
            .src_queue_family_index(self.queue_family_index)
            .dst_queue_family_index(self.queue_family_index)
            .image(render_targets.rendered_depth_image)
            .subresource_range(vk::ImageSubresourceRange::default()
                .aspect_mask(vk::ImageAspectFlags::DEPTH)
                .level_count(1)
                .layer_count(1));
        let image_memory_barriers = [skybox_image_barrier, clouds_image_barrier, rendered_image_barrier, pre_pass_image_barrier, ambient_clouds_image_barrier, depth_image_barrier];
        let dep = vk::DependencyInfo::default().image_memory_barriers(&image_memory_barriers);
        self.device.cmd_pipeline_barrier2(cmd, &dep);



        
        // self.device.cmd_bind_pipeline(
        //     cmd,
        //     vk::PipelineBindPoint::COMPUTE,
        //     self.compute_pipelines[COMPUTE_FULLSCREEN]["main"],
        // );

        let viewport = vk::Viewport::default().height(size.y as f32).width(size.x as f32).x(0f32).y(0f32).min_depth(0f32).max_depth(1f32);
        let render_area = vk::Rect2D::default().extent(vk::Extent2D::default().width(size.x as u32).height(size.y as u32));

        let color_attachment = vk::RenderingAttachmentInfo::default()
            .clear_value(vk::ClearValue { color: vk::ClearColorValue { float32: [0f32; 4] } })
            .load_op(vk::AttachmentLoadOp::DONT_CARE)
            .store_op(vk::AttachmentStoreOp::STORE)
            .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .image_view(render_targets.rendered_image_view);
        let depth_attachment = vk::RenderingAttachmentInfo::default()
            .clear_value(vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth: 1f32, stencil: 0 } })
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::DONT_CARE)
            .image_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
            .image_view(render_targets.rendered_depth_image_image_view);
        let color_attachments = [color_attachment];
        let rendering_info = vk::RenderingInfo::default()
            .color_attachments(&color_attachments)
            .depth_attachment(&depth_attachment)
            .layer_count(1)
            .render_area(render_area)
            .view_mask(0);

        self.device.cmd_set_viewport(cmd, 0, &[viewport]);
        self.device.cmd_set_scissor(cmd, 0, &[render_area]);
        
        self.device.cmd_begin_rendering(cmd, &rendering_info);

        // render background skybox and clouds
        self.device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, *self.graphics_pipelines[RASTERIZED_SKY]);
        self.extended_dynamic_state3_device.cmd_set_polygon_mode(cmd, vk::PolygonMode::FILL);
        self.device.cmd_draw(cmd, 6, 1, 0, 0);

        
        let polygon_mode = match self.debug_type {
            1 => vk::PolygonMode::LINE,
            2 => vk::PolygonMode::POINT,
            _ => vk::PolygonMode::FILL,
        };

        /*
        // render objs using mesh shaders (passthrough) 
        self.device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, *self.graphics_pipelines[RASTERIZED_MS_PASSTHROUGH_SPV]);
        self.extended_dynamic_state3_device.cmd_set_polygon_mode(cmd, if self.wireframe { vk::PolygonMode::LINE } else { vk::PolygonMode::FILL });
        let triangle_count = self.index_count / 3;
        self.device.cmd_push_constants(cmd, self.main_pipeline_layout, vk::ShaderStageFlags::ALL, 0, bytemuck::bytes_of(&triangle_count));
        self.mesh_shader_device.cmd_draw_mesh_tasks(cmd,  triangle_count.div_ceil(32), 1, 1);
        */

        // render objs (tesselated)
        /*
        self.device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, *self.graphics_pipelines[RASTERIZED_MS_TESSELALTION_SPV]);
        self.extended_dynamic_state3_device.cmd_set_polygon_mode(cmd, if self.wireframe { vk::PolygonMode::LINE } else { vk::PolygonMode::FILL });
        let triangle_count = self.index_count / 3;
        self.mesh_shader_device.cmd_draw_mesh_tasks(cmd,  triangle_count, 1, 1);
        */

        // render other objs
        /*
        self.device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, *self.graphics_pipelines[RASTERIZED_MS_GENERATED_1_SPV]);
        self.extended_dynamic_state3_device.cmd_set_polygon_mode(cmd, if wireframe { vk::PolygonMode::LINE } else { vk::PolygonMode::FILL });
        for x in -1..1i32 {
            for y in -0..1i32 {
                for z in -1..1i32 {
                    #[derive(Clone, Copy, Pod, Zeroable)]
                    #[repr(C)]
                    struct PushConstantsStuff {
                        chunk_offset: vek::Vec3::<i32>,
                        lod: u32,
                    }
                    
                    let chunk_offset = vek::Vec3::<i32>::new(x, y, z);
                    /*
                    int3 group_offset = (int3)gid + chunk_offset_cs * 8;
                    float3 chunk_offset_ws = (float3)CHUNK_SIZE * group_offset; 
                    float3 chunk_center = (float3)CHUNK_SIZE * group_offset + (float3)CHUNK_SIZE * 0.5; 
                    let lod = floor(clamp(distance(chunk_center, uniforms.position.xyz) / 100, 0, 2));
                    */
                    let lod = 0;
                    let pc = PushConstantsStuff {
                        chunk_offset,
                        lod,
                    };
                    self.device.cmd_push_constants(cmd, self.main_pipeline_layout, vk::ShaderStageFlags::ALL, 0, bytemuck::bytes_of(&pc));
                    self.mesh_shader_device.cmd_draw_mesh_tasks(cmd,  8, 8, 8);
                }
            }
        }
        */

        // render grass
        /*
        self.device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, *self.graphics_pipelines[RASTERIZED_MS_GENERATED_GRASS_SPV]);
        self.extended_dynamic_state3_device.cmd_set_polygon_mode(cmd, if self.wireframe { vk::PolygonMode::LINE } else { vk::PolygonMode::FILL });
        self.mesh_shader_device.cmd_draw_mesh_tasks(cmd,  16, 16, 1);
        */

        for model in self.models.iter_mut() {
            model.compute_matrices();
        }

        
        self.extended_dynamic_state3_device.cmd_set_polygon_mode(cmd, polygon_mode);

        // render models
        self.device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, *self.graphics_pipelines[RASTERIZED]);
        for (_, model) in self.models.iter().enumerate() {
            model.render(cmd, &self.device, self.main_pipeline_layout);
        }
        
        self.device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, *self.graphics_pipelines[RASTERIZED_INSTANCED]);
        let model = self.models.last().unwrap();
        
        let mut instances: Vec<vek::Vec3<f32>> = vec![];

        for x in 0..64 {
            for y in 0..64 {
                instances.push(vek::Vec3::new(x as f32 * -2f32, 15f32, -y as f32 * 2f32));
            }
        } 
        model.render_instanced(cmd, &self.device, self.main_pipeline_layout, &instances, scratch_buffer);
        

        // render chunks
        // self.device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, *self.graphics_pipelines[RASTERIZED_MS_CHUNKS]);
        self.device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, *self.graphics_pipelines[RASTERIZED_CHUNKS]);
        // self.extended_dynamic_state3_device.cmd_set_polygon_mode(cmd, polygon_mode);
        self.terrain.render_all_chunks(&mut ctx, cmd, scratch_buffer, &self.materials);
    
        self.device.cmd_end_rendering(cmd);
        // self.device.cmd_end_query(cmd, pipeline_statistics_query_pool, 0);

        // self.device.cmd_dispatch(cmd, size.x.div_ceil(8), size.y.div_ceil(8), 1);

        
        // transition rendered image from color attachment to sampled shader read (for bloom passes)
        let rendered_image_barrier = vk::ImageMemoryBarrier2::default()
            .old_layout(vk::ImageLayout::GENERAL)
            .new_layout(vk::ImageLayout::GENERAL)
            .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
            .dst_access_mask(vk::AccessFlags2::MEMORY_READ)
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_queue_family_index(self.queue_family_index)
            .dst_queue_family_index(self.queue_family_index)
            .image(render_targets.rendered_image)
            .subresource_range(subresource_range);
        let full_passes_bloom = vk::ImageMemoryBarrier2::default()
            .old_layout(vk::ImageLayout::UNDEFINED)
            .new_layout(vk::ImageLayout::GENERAL)
            .src_access_mask(vk::AccessFlags2::NONE)
            .dst_access_mask(vk::AccessFlags2::SHADER_WRITE | vk::AccessFlags2::SHADER_READ)
            .src_stage_mask(vk::PipelineStageFlags2::NONE)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_queue_family_index(self.queue_family_index)
            .dst_queue_family_index(self.queue_family_index)
            .image(render_targets.bloom_image)
            .subresource_range(vk::ImageSubresourceRange::default().level_count(vk::REMAINING_MIP_LEVELS).layer_count(1).aspect_mask(vk::ImageAspectFlags::COLOR).base_mip_level(0).base_array_layer(0));
        let image_memory_barriers = [rendered_image_barrier, full_passes_bloom];
        let dep = vk::DependencyInfo::default().image_memory_barriers(&image_memory_barriers);
        self.device.cmd_pipeline_barrier2(cmd, &dep);   


        let image_memory_barriers = [full_passes_bloom];
        let dep = vk::DependencyInfo::default().image_memory_barriers(&image_memory_barriers);
        self.device.cmd_pipeline_barrier2(cmd, &dep);

        
        #[derive(Debug, Clone, Copy, Pod, Zeroable)]
        #[repr(C)]
        struct BloomPushConstantData {
            previous_bloom_size: vek::Vec2<f32>,
            src_sampled_img_idx: u32,
            dst_storage_img_idx: u32,
        }

        
        self.device.cmd_write_timestamp2(cmd, vk::PipelineStageFlags2::ALL_COMMANDS, query_pool, query_pool_statistics::MAIN_FRAME_TO_POST_PROCESS_QUERY);

        // execute bloom downsample passes
        self.device.cmd_bind_pipeline(
            cmd,
            vk::PipelineBindPoint::COMPUTE,
            self.compute_pipelines[COMPUTE_POST_PROCESS][BLOOM_DOWNSAMPLE_ENTRY_POINT],
        );

        // there is no need to go down to the largest mip since we will be sampling from a smaller mip anyways
        let minimum_upsampling_mip = 2; 

        for mip in 0..(render_targets.bloom_mip_image_views.len() as u32-1) {
            // no need to pipeline barrier for the first pass, as we just waited for the render texture image to finish right before this
            if mip > 0 {
                // wait on previous mip level to be done
                let previous_mip_level_subresource_range = vk::ImageSubresourceRange::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .base_array_layer(0)
                    .layer_count(1)
                    .base_mip_level(mip)
                    .level_count(1);
                let previous_mip_image_memory_barrier = vk::ImageMemoryBarrier2::default()
                    .old_layout(vk::ImageLayout::GENERAL)
                    .new_layout(vk::ImageLayout::GENERAL)
                    .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags2::SHADER_READ)
                    .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                    .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                    .src_queue_family_index(self.queue_family_index)
                    .dst_queue_family_index(self.queue_family_index)
                    .image(render_targets.bloom_image)
                    .subresource_range(previous_mip_level_subresource_range);
                let barriers = [previous_mip_image_memory_barrier];
                let dep = vk::DependencyInfo::default().image_memory_barriers(&barriers);
                self.device.cmd_pipeline_barrier2(cmd, &dep);
            }
            
            
            let previous_mip_size = size / (1 << (mip)); // larger mip
            let next_mip_size = size / (1 << (mip+1)); // smaller mip

            let downsample_dispatch_push_constants = BloomPushConstantData {
                previous_bloom_size: previous_mip_size.as_::<f32>(),
                src_sampled_img_idx: if mip == 0 { rendered_image_sampler_index } else { mip + bloom_sampled_images_specific_mip_image_views_start_index },
                dst_storage_img_idx: mip + bloom_storage_images_start_index + 1,
            };

            //log::info!("{:?}", downsample_dispatch_push_constants);

            self.device.cmd_push_constants(cmd, self.main_pipeline_layout, vk::ShaderStageFlags::ALL, 0, bytemuck::bytes_of(&downsample_dispatch_push_constants));
            self.device.cmd_dispatch(cmd, next_mip_size.x.div_ceil(8), next_mip_size.y.div_ceil(8), 1);
        }

        let full_passes_bloom = vk::ImageMemoryBarrier2::default()
            .old_layout(vk::ImageLayout::GENERAL)
            .new_layout(vk::ImageLayout::GENERAL)
            .src_access_mask(vk::AccessFlags2::SHADER_WRITE | vk::AccessFlags2::SHADER_READ)
            .dst_access_mask(vk::AccessFlags2::SHADER_WRITE | vk::AccessFlags2::SHADER_READ)
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_queue_family_index(self.queue_family_index)
            .dst_queue_family_index(self.queue_family_index)
            .image(render_targets.bloom_image)
            .subresource_range(vk::ImageSubresourceRange::default().level_count(vk::REMAINING_MIP_LEVELS).layer_count(1).aspect_mask(vk::ImageAspectFlags::COLOR).base_mip_level(0).base_array_layer(0));
        let image_memory_barriers = [full_passes_bloom];
        let dep = vk::DependencyInfo::default().image_memory_barriers(&image_memory_barriers);
        self.device.cmd_pipeline_barrier2(cmd, &dep);

        // execute bloom upsample passes
        self.device.cmd_bind_pipeline(
            cmd,
            vk::PipelineBindPoint::COMPUTE,
            self.compute_pipelines[COMPUTE_POST_PROCESS][BLOOM_UPSAMPLE_ENTRY_POINT],
        );

        for mip in (minimum_upsampling_mip..(render_targets.bloom_mip_image_views.len() as u32 - 1)).rev() {
            // no need to pipeline barrier for the very first pass (we did a full pipeline barrier for the entire bloom image right before this)
            if mip != render_targets.bloom_mip_image_views.len() as u32 - 2 {
                // wait on previous mip level to be done
                let previous_mip_level_subresource_range = vk::ImageSubresourceRange::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .base_array_layer(0)
                    .layer_count(1)
                    .base_mip_level(mip+1)
                    .level_count(1);
                let previous_mip_image_memory_barrier = vk::ImageMemoryBarrier2::default()
                    .old_layout(vk::ImageLayout::GENERAL)
                    .new_layout(vk::ImageLayout::GENERAL)
                    .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags2::SHADER_READ)
                    .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                    .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                    .src_queue_family_index(self.queue_family_index)
                    .dst_queue_family_index(self.queue_family_index)
                    .image(render_targets.bloom_image)
                    .subresource_range(previous_mip_level_subresource_range);
                let barriers = [previous_mip_image_memory_barrier];
                let dep = vk::DependencyInfo::default().image_memory_barriers(&barriers);
                self.device.cmd_pipeline_barrier2(cmd, &dep);
            }
            
            
            let previous_mip_size = size / (1 << (mip+1)); // smaller mip
            let next_mip_size = size / (1 << (mip)); // larger mip

            let upsample_dispatch_push_constants = BloomPushConstantData {
                previous_bloom_size: previous_mip_size.as_::<f32>(),
                src_sampled_img_idx: mip + bloom_sampled_images_specific_mip_image_views_start_index + 1,
                dst_storage_img_idx: mip + bloom_storage_images_start_index,
            };

            //log::info!("{:?}", upsample_dispatch_push_constants);

            self.device.cmd_push_constants(cmd, self.main_pipeline_layout, vk::ShaderStageFlags::ALL, 0, bytemuck::bytes_of(&upsample_dispatch_push_constants));
            self.device.cmd_dispatch(cmd, next_mip_size.x.div_ceil(8), next_mip_size.y.div_ceil(8), 1);
        }

        let entire_bloom_image = vk::ImageMemoryBarrier2::default()
            .old_layout(vk::ImageLayout::GENERAL)
            .new_layout(vk::ImageLayout::GENERAL)
            .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags2::SHADER_READ)
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_queue_family_index(self.queue_family_index)
            .dst_queue_family_index(self.queue_family_index)
            .image(render_targets.bloom_image)
            .subresource_range(vk::ImageSubresourceRange::default().level_count(vk::REMAINING_MIP_LEVELS).layer_count(1).aspect_mask(vk::ImageAspectFlags::COLOR).base_mip_level(0).base_array_layer(0));
        let swapchain_image_undefined_to_blit_dst_layout_transition = vk::ImageMemoryBarrier2::default()
            .old_layout(vk::ImageLayout::UNDEFINED)
            .new_layout(vk::ImageLayout::GENERAL)
            .src_access_mask(vk::AccessFlags2::NONE)
            .dst_access_mask(vk::AccessFlags2::SHADER_WRITE)
            .src_stage_mask(vk::PipelineStageFlags2::NONE)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_queue_family_index(self.queue_family_index)
            .dst_queue_family_index(self.queue_family_index)
            .image(swapchain_image)
            .subresource_range(subresource_range);
        let image_memory_barriers = [entire_bloom_image, swapchain_image_undefined_to_blit_dst_layout_transition];
        let dep = vk::DependencyInfo::default().image_memory_barriers(&image_memory_barriers);
        self.device.cmd_pipeline_barrier2(cmd, &dep);     

        self.device.cmd_bind_pipeline(
            cmd,
            vk::PipelineBindPoint::COMPUTE,
            self.compute_pipelines[COMPUTE_POST_PROCESS][WRITE_SWAPCHAIN_IMAGE_ENTRY_POINT],
        );

        // have to re-push the constants since the bloom passes have their own constants
        self.device.cmd_push_constants(
            cmd,
            self.main_pipeline_layout,
            vk::ShaderStageFlags::ALL,
            0,
            bytes_of(&push_constants)
        );

        // have to re-push the constants since the bloom passes have their own constants
        self.device.cmd_push_constants(
            cmd,
            self.main_pipeline_layout,
            vk::ShaderStageFlags::ALL,
            0,
            bytes_of(&push_constants)
        );

        self.device.cmd_dispatch(cmd, window_size_no_downscale.x.div_ceil(8), window_size_no_downscale.y.div_ceil(8), 1);
        
        let blit_dst_to_present_layout_transition = vk::ImageMemoryBarrier2::default()
            .old_layout(vk::ImageLayout::GENERAL)
            .new_layout(vk::ImageLayout::PRESENT_SRC_KHR)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .dst_access_mask(vk::AccessFlags2::NONE)
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .dst_stage_mask(vk::PipelineStageFlags2::NONE)
            .src_queue_family_index(self.queue_family_index)
            .dst_queue_family_index(self.queue_family_index)
            .image(swapchain_image)
            .subresource_range(subresource_range);

        let image_memory_barriers = [blit_dst_to_present_layout_transition];
        let dep = vk::DependencyInfo::default().image_memory_barriers(&image_memory_barriers);
        self.device.cmd_pipeline_barrier2(cmd, &dep);

        
        self.device.cmd_write_timestamp2(cmd, vk::PipelineStageFlags2::ALL_COMMANDS, query_pool, query_pool_statistics::ENTIRE_FRAME_QUERY_FINISH);
        self.device.end_command_buffer(cmd).unwrap();
        let now = Instant::now();
        self.last_frame_cpu_cmd_record_duration = now - cpu_cmd_record_start;

        let cmds = [cmd];
        let wait_masks = [vk::PipelineStageFlags::ALL_COMMANDS | vk::PipelineStageFlags::ALL_GRAPHICS | vk::PipelineStageFlags::COMPUTE_SHADER];
        let submit_info = vk::SubmitInfo::default()
            .command_buffers(&cmds)
            .signal_semaphores(&render_finished_semaphore)
            .wait_dst_stage_mask(&wait_masks)
            .wait_semaphores(&present_complete_semaphores);

        self.device
            .queue_submit(self.queue, &[submit_info], end_fence)
            .unwrap();

        let swapchains = [self.swapchain];
        let indices = [acquired_swapchain_image_index];
        let present_info = vk::PresentInfoKHR::default()
            .swapchains(&swapchains)
            .image_indices(&indices)
            .wait_semaphores(&render_finished_semaphore);

        let suboptimal = self.swapchain_loader
            .queue_present(self.queue, &present_info)
            .unwrap();

        // self.device.wait_for_fences(&[end_fence], true, u64::MAX).unwrap();
        
        self.frame_count += 1;
        if suboptimal {
            self.recreate_swapchain();
        }
    }
    */

    pub unsafe fn destroy(mut self) {
        self.context.device.device_wait_idle().unwrap();
        let mut allocator = self.context.allocator.lock().unwrap();
        

        // self.scene.destroy(&self.device, &self.acceleration_structure_device, &mut self.allocator);
        self.terrain.destroy(&self.context.acceleration_structure_device, &self.context.device, &mut allocator);
        log::info!("destroyed scene");

        self.materials_buffer.destroy(&self.context.device, &mut allocator);
        for material in self.materials {
            material.destroy(&self.context.device, &mut allocator);
        }
        
        for model in self.models {
            model.destroy(&self.context.acceleration_structure_device, &self.context.device, &mut allocator);
        }
               
        self.skybox.destroy(&self.context.device, &mut allocator);
        log::info!("destroyed skybox");

        self.uniform_buffer.destroy(&self.context.device, &mut allocator);
        log::info!("destroyed per frame uniform buffer");    
        
        self.debug_text.destroy(&self.context.device, &mut allocator);
        log::info!("destroyed debug text buffer");

        self.counters_of_various_types.destroy(&self.context.device, &mut allocator);
        log::info!("destroyed various counters");

        self.render_targets.destroy_rt_images_and_image_views(&self.context.device, &mut allocator);
        log::info!("destroyed const descriptor sets");

        self.tlas.destroy(&self.context.acceleration_structure_device, &self.context.device, &mut allocator);
        log::info!("destroyed TLAS");


        drop(allocator);
        
        self.context.destroy();
    }
}


pub fn create_pipeline_create_settings(
    readback_performance_queries: bool,
    downscale_factor: u32,
) -> Vec<pipeline::PipelineCreateSettings> {
    let spec_constants_bitflags = if readback_performance_queries { 1u32 } else { 0 };
    
    let spec_constants = vec![
        spec_constants_bitflags,
        skybox::SKYBOX_RESOLUTION, skybox::CLOUDS_RESOLUTION, skybox::AMBIENT_SKYBOX_RESOLUTION,
        downscale_factor,
        scene::VXGI_TEXTURE_SIZE
    ];
    
    let settings = vec![pipeline::PipelineCreateSettings {
        pipeline_debug_name: "post process compute pipeline",
        wtf_kind_of_pipeline_is_this: pipeline::PipelineCreateType::Compute { entry_points: &[WRITE_SWAPCHAIN_IMAGE_ENTRY_POINT, BLOOM_DOWNSAMPLE_ENTRY_POINT, BLOOM_UPSAMPLE_ENTRY_POINT] },
        spec_constants: Some(spec_constants.clone()),
        file_name_without_extension: COMPUTE_POST_PROCESS,
    }, pipeline::PipelineCreateSettings {
        pipeline_debug_name: "sky compute pipeline",
        wtf_kind_of_pipeline_is_this: pipeline::PipelineCreateType::Compute { entry_points: &[WRITE_SKYBOX_ENTRY_POINT, WRITE_CLOUDS_ENTRY_POINT, BLUR_AMBIENT_SKYBOX_ENTRY_POINT] },
        spec_constants: Some(spec_constants.clone()),
        file_name_without_extension: COMPUTE_SKY,
    }, pipeline::PipelineCreateSettings {
        pipeline_debug_name: "compute fullscreen shader",
        wtf_kind_of_pipeline_is_this: pipeline::PipelineCreateType::Compute { entry_points: &["main", "prepass"] },
        spec_constants: Some(spec_constants.clone()),
        file_name_without_extension: COMPUTE_FULLSCREEN,
    }, pipeline::PipelineCreateSettings {
        pipeline_debug_name: "compute voxels",
        wtf_kind_of_pipeline_is_this: pipeline::PipelineCreateType::Compute { entry_points: &["main"] },
        spec_constants: Some(spec_constants.clone()),
        file_name_without_extension: COMPUTE_VOXELS,
    }, pipeline::PipelineCreateSettings {
        pipeline_debug_name: "compute SDF shader",
        wtf_kind_of_pipeline_is_this: pipeline::PipelineCreateType::Compute { entry_points: &["main", "main2", "compute_chunk_sdf"] },
        spec_constants: Some(spec_constants.clone()),
        file_name_without_extension: COMPUTE_SDF,
    }, pipeline::PipelineCreateSettings {
        pipeline_debug_name: "rasterized sky",
        wtf_kind_of_pipeline_is_this: pipeline::PipelineCreateType::Graphics { face_culling: false },
        spec_constants: Some(spec_constants.clone()),
        file_name_without_extension: RASTERIZED_SKY,
    }, pipeline::PipelineCreateSettings {
        pipeline_debug_name: "rasterized models",
        wtf_kind_of_pipeline_is_this: pipeline::PipelineCreateType::Graphics { face_culling: true },
        spec_constants: Some(spec_constants.clone()),
        file_name_without_extension: RASTERIZED,
    }, pipeline::PipelineCreateSettings {
        pipeline_debug_name: "rasterized models instanced",
        wtf_kind_of_pipeline_is_this: pipeline::PipelineCreateType::Graphics { face_culling: true },
        spec_constants: Some(spec_constants.clone()),
        file_name_without_extension: RASTERIZED_INSTANCED,
    }, pipeline::PipelineCreateSettings {
        pipeline_debug_name: "rasterized chunks",
        wtf_kind_of_pipeline_is_this: pipeline::PipelineCreateType::Graphics { face_culling: true },
        spec_constants: Some(spec_constants.clone()),
        file_name_without_extension: RASTERIZED_CHUNKS,
    }, pipeline::PipelineCreateSettings {
        pipeline_debug_name: "rasterized chunks (mesh shaders)",
        wtf_kind_of_pipeline_is_this: pipeline::PipelineCreateType::GraphicsMeshShader { face_culling: true, task_shader: false },
        spec_constants: Some(spec_constants.clone()),
        file_name_without_extension: RASTERIZED_MS_CHUNKS,
    }, pipeline::PipelineCreateSettings {
        pipeline_debug_name: "compute vxgi shader",
        wtf_kind_of_pipeline_is_this: pipeline::PipelineCreateType::Compute { entry_points: &["voxelize", "mip_map_downsample"] },
        spec_constants: Some(spec_constants.clone()),
        file_name_without_extension: COMPUTE_VXGI,
    }, pipeline::PipelineCreateSettings {
        pipeline_debug_name: "mesh shader grass",
        wtf_kind_of_pipeline_is_this: pipeline::PipelineCreateType::GraphicsMeshShader { face_culling: true, task_shader: true },
        spec_constants: Some(spec_constants.clone()),
        file_name_without_extension: RASTERIZED_MS_GENERATED_GRASS_SPV,
    }];

    settings
}