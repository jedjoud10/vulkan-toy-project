use lye::TaggedStructure;
use lye::vk;
use bytemuck::Pod;
use bytemuck::Zeroable;
use bytemuck::bytes_of;
use bytemuck::cast_slice;
use bytesize::ByteSize;
use rayon::iter::IntoParallelIterator;
use rayon::iter::ParallelExtend;
use rayon::iter::ParallelIterator;
use crate::assets;
use crate::material::GpuMaterialInfo;
use crate::model;
use crate::camera::Camera;
use crate::vehicle::Vehicle;
use crate::player::Player;
use crate::ray_tracing;
use crate::scene;
use crate::statistics;
use crate::debug_text;
use crate::input::Button;
use crate::input::Input;
use crate::material::Material;
use crate::per_frame_data;
use crate::task_graph::ComputeTaskBuilder;
use crate::task_graph::VirtualImage;
use crate::terrain;
use winit::event::MouseButton;
use std::any::TypeId;
use std::collections::HashMap;
use std::ops::ControlFlow;
use std::sync::Arc;
use std::time::Duration;
use std::time::Instant;
use std::fmt::Write;
use winit::event_loop::ActiveEventLoop;
use winit::keyboard::KeyCode;
use winit::raw_window_handle::HasDisplayHandle;
use winit::window::Window;
use rapier3d::prelude::*;

use crate::pipeline;
use crate::skybox;
use crate::buffer;
use crate::others;
use crate::per_frame_data::PerFrameData;
use crate::render_targets_data::RenderTargetsData;

const COMPUTE_POST_PROCESS: &str = "compute_post_process";
const COMPOSITING_ENTRY_POINT: &str = "composite";
const BLOOM_UPSAMPLE_ENTRY_POINT: &str = "bloom_upsample";
const BLOOM_DOWNSAMPLE_ENTRY_POINT: &str = "bloom_downsample";
const WRITE_SWAPCHAIN_IMAGE_ENTRY_POINT: &str = "write_swapchain_image";
const COMPUTE_SKY: &str = "compute_sky";
const WRITE_CLOUDS_ENTRY_POINT: &str = "write_clouds";
const WRITE_SKYBOX_ENTRY_POINT: &str = "write_skybox";
const BLUR_AMBIENT_SKYBOX_ENTRY_POINT: &str = "blur_skybox_ambient";
const COMPUTE_FULLSCREEN: &str = "fullscreen";
const COMPUTE_FULLSCREEN_CLOUDS: &str = "compute_clouds";


const COMPUTE_SDF: &str = "compute_sdf";
const COMPUTE_LIGHTPROBES: &str = "compute_lightprobes";
pub const COMPUTE_VOXELS: &str = "compute_voxels";
const COMPUTE_VXGI: &str = "compute_vxgi";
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

type CurrentPlayer = Player;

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

    stats_tracker: statistics::StatisticsTracker,

    // other CPU stuff
    pub was_resized: bool,
    pub window: Arc<Window>,
    pub input: Input,    
    last_frame_cpu_cmd_record_duration: Duration,
    frame_count: u64,
    sun: vek::Vec3<f32>,
    args: crate::Args,

    // physics
    physics_world: PhysicsWorld,
    player: CurrentPlayer,
    camera: Camera,
    ticker: f32,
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

        let surface_settings = Some(crate::context::SurfaceSettings {
            raw_display_handle,
            window: window.clone()
        });

        let context_settings = crate::context::ContextSettings {
            log_alloc_leaks_on_shutdown: args.log_alloc_leaks,
            pipeline_settings: create_pipeline_create_settings(args.readback_performance_queries, args.downscale_factor),
            frames_in_flight: args.frames_in_flight,
        };

        let mut ctx = crate::context::GraphicsContext::new(surface_settings, context_settings);

        for i in 0..ctx.frames_in_flight.len() {
            let chunk_generation: crate::terrain::PerFrameChunkGenerationData = crate::terrain::PerFrameChunkGenerationData::create(&ctx);

            let per_frame_data: &mut PerFrameData = ctx.frames_in_flight[i].as_mut().unwrap();
            per_frame_data.other_data.insert(TypeId::of::<crate::terrain::PerFrameChunkGenerationData>(), Box::new(chunk_generation));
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

        let material_config_data = assets::load_from_root(&"materials/materials.toml").unwrap();
        let value = str::from_utf8(&material_config_data).unwrap().parse::<toml::Table>().unwrap();

        let zipped = &value["zipped"].as_array().unwrap();
        let unzipped = &value["unzipped"].as_array().unwrap();

        let zipped_material_names = zipped.iter().map(|x| x.as_str().unwrap()).collect::<Vec<_>>();
        let unzipped_material_names = unzipped.iter().map(|x| x.as_str().unwrap()).collect::<Vec<_>>();
        

        let mut materials = Vec::<Material>::new();
        materials.par_extend(unzipped_material_names.into_par_iter().map(|name| Material::new(&ctx, name)));
        materials.par_extend(zipped_material_names.into_par_iter().map(|name| Material::new_packed_zip(&ctx, name)));

        let materials_buffer = buffer::create_buffer_gpu_with_flags_super(&ctx, materials.len() * size_of::<GpuMaterialInfo>(), "gpu materials buffer", vk::BufferUsageFlags::TRANSFER_DST);
        let debug_text = debug_text::DebugText::new(&ctx);

        // The world owns every structure needed by the simulation.
        let mut physics_world = PhysicsWorld::new();
        physics_world.gravity = Vector::new(0.0, -9.81, 0.0);

        /* Create the ground. */
        physics_world.insert_collider(ColliderBuilder::cuboid(100.0, 5.0, 100.0), None);

        let player = CurrentPlayer::new(&mut physics_world);
        let camera = Camera::new();

        Self {
            ticker: 0f32,
            tlas,
            counters_of_various_types,

            physics_world,

            // scene,

            materials_buffer,
            materials,

            last_frame_cpu_cmd_record_duration: Default::default(),
            frame_count: 0,
            click_type: 0,
            input: Default::default(),
            player, camera,
            window,
            render_targets,
            skybox,
            was_resized: false,
            sun: vek::Vec3::new(1f32, 0.3f32,0.5f32).normalized(),
            debug_type: 0,
            stats_tracker: statistics::StatisticsTracker::new(),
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
        self.render_targets.recreate_rt_images_and_image_views_and_update_descriptor_sets(ctx, extent, self.args.downscale_factor);
        self.context.device.device_wait_idle().unwrap();
    }

    pub unsafe fn pre_render(&mut self, delta: f32) -> ControlFlow<()> {
        let size = self.window.inner_size().cast::<f32>();

        self.player.update_input(&self.input);

        let physics_tick_delta = 1f32/60f32;
        while self.ticker > physics_tick_delta {
            self.ticker -= physics_tick_delta;
            self.player.last_state = self.player.current_state.clone();
            self.physics_world.step();
            self.player.update_physics(&mut self.physics_world, physics_tick_delta);
        }
        
        let interp = (self.ticker / physics_tick_delta).clamp(0f32, 1f32);
        self.player.update_frame(interp, delta);

        self.ticker += delta;
        
        self.camera.position = self.player.camera_position;
        /*
        self.camera.position = self.player.interpolated_position + vek::Vec3::<f32>::new(0f32, 1.7, 0f32);
        */
        self.camera.rotation = self.player.head_rotation_global;
        self.camera.update_camera(size.width / size.height);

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

        let shift = self.input.get_button(Button::Keyboard(KeyCode::ShiftLeft)).held();

        if self.input.get_button(Button::Keyboard(KeyCode::KeyR)).pressed() {
            self.context.recompiler.request(shift);
        }

        if self.input.get_button(Button::Keyboard(KeyCode::KeyK)).pressed() {
            self.terrain.force_recompute(&mut self.physics_world);
        }


        if self.input.get_button(Button::Keyboard(KeyCode::KeyJ)).pressed() {
            // let report = self.allocator.generate_report();
            // log::debug!("{:?}", report);
        }
        if self.input.get_button(Button::Mouse(MouseButton::Middle)).held() {
            self.sun = self.camera.forward();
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
            wait_fence_duration,
            acquire_swapchain_duration,
            ..
        } = data;

        let PerFrameData {
            main_descriptor_set,
            cmd,
            scratch_buffer,
            other_data,
            query_pools,
            timeline_semaphore,
            ..
        } = &mut per_frame_data;

        let main_descriptor_set = *main_descriptor_set;
        let cmd = *cmd;

        let hash_map = other_data;

        let mut disjoint = hash_map.get_disjoint_mut([
            &TypeId::of::<crate::terrain::PerFrameChunkGenerationData>(),
            &TypeId::of::<crate::buffer::Buffer>()
        ]);

        let chunk_generation = disjoint[0].take().unwrap().downcast_mut::<crate::terrain::PerFrameChunkGenerationData>().unwrap();        

        let mut storage_images_allocator = per_frame_data::BindlessImageAllocator::new();
        storage_images_allocator.push(swapchain_image_view);
        storage_images_allocator.push(self.render_targets.rendered_image.view);
        storage_images_allocator.push(self.skybox.skybox_array_image_view);
        storage_images_allocator.push(self.skybox.ambient_skybox_array_image_view);
        storage_images_allocator.push(self.skybox.clouds_image_view);
        storage_images_allocator.push(chunk_generation.readback_voxel_image.image_view);
        storage_images_allocator.push(self.render_targets.clouds_image.view);
        storage_images_allocator.push(self.skybox.baked_clouds_image.view);
        storage_images_allocator.push(self.skybox.shadow_cloud_map_image.view);
        storage_images_allocator.push(self.render_targets.rendered_depth.view);
        
                
        // add bloom storage image views
        let bloom_storage_images_start_index = self.render_targets.bloom_image.add_mip_views_to_allocator(&mut storage_images_allocator);

        // create bindless descriptor write for storage buffers
        let mut storage_buffer_allocator = per_frame_data::BindlessBufferAllocator::new();
        storage_buffer_allocator.push(self.uniform_buffer.buffer);
        storage_buffer_allocator.push(self.debug_text.buffer.buffer);
        storage_buffer_allocator.push(vk::Buffer::null());
        storage_buffer_allocator.push(self.materials_buffer.buffer);
        
        // create bindless descriptor write for image samplers
        let mut sampled_images_allocator = per_frame_data::PerFrameAllocator::new();
        sampled_images_allocator.push(self.skybox.skybox_image_view);
        sampled_images_allocator.push(self.skybox.ambient_skybox_image_view);
        sampled_images_allocator.push(self.skybox.clouds_image_view);
        sampled_images_allocator.push(self.render_targets.clouds_image.view);
        sampled_images_allocator.push(self.skybox.baked_clouds_image.view);
        sampled_images_allocator.push(self.skybox.shadow_cloud_map_image.view);
        sampled_images_allocator.push(self.render_targets.rendered_depth.view);
        
        let rendered_image_sampler_index = sampled_images_allocator.push(self.render_targets.rendered_image.view);
        
        // add bloom sampled image views
        let bloom_sampled_images_entire_bloom_image_index = sampled_images_allocator.push(self.render_targets.bloom_image.view);
        let bloom_sampled_images_specific_mip_image_views_start_index = self.render_targets.bloom_image.add_mip_views_to_allocator(&mut sampled_images_allocator);

        // add material sampled image views
        for material in self.materials.iter_mut() {
            material.add_per_frame_sampled_images(&mut sampled_images_allocator);
        }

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
            .push(&mut acceleration_structure_write_tmp);

        let device = &self.context.device;
        
        device.update_descriptor_sets(&[
            storage_images_allocator.to_descriptor_bindings(main_descriptor_set, vk::DescriptorType::STORAGE_IMAGE, 0),
            storage_buffer_allocator.to_descriptor_bindings(main_descriptor_set, vk::DescriptorType::STORAGE_BUFFER, 1),
            sampled_images_allocator.to_descriptor_bindings(main_descriptor_set, vk::DescriptorType::SAMPLED_IMAGE, 2),
            sampler_states_write,
            acceleration_structure_write],
            &[]
        );

        
        let queue_family_index = self.context.queue_family_index;
        let cmd_buffer_begin_info = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        device.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty()).unwrap();
        device.begin_command_buffer(cmd, &cmd_buffer_begin_info).unwrap();
        scratch_buffer.begin_of_cmd_recording(queue_family_index, device, cmd);
        query_pools.reset(&device, cmd);

        let cpu_cmd_record_start = Instant::now();
        
        device.cmd_fill_buffer(cmd, self.counters_of_various_types.buffer, 0, vk::WHOLE_SIZE, 0);
                        
        let subresource_range = vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .level_count(1)
            .layer_count(1);

                        
        let depth_subresource_range = vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::DEPTH)
            .level_count(1)
            .layer_count(1);

        if self.context.recompiler.recompiling {
            dbgtext_writeln!(&mut self.debug_text, "SHADERS RECOMPILING ...");
        } else {
            let stats = self.context.recompiler.last_stats.unwrap();

            if stats.num_shaders_errors > 0 {
                dbgtext_writeln!(&mut self.debug_text, "SHADER COMPILATION ERROR CHECK LOGS");
            } 
            
            dbgtext_writeln!(&mut self.debug_text, "COMPILED SHADERS IN {:.2}s", stats.time_taken);
            dbgtext_writeln!(&mut self.debug_text, "COMPILATION STATS: [E: {}, S: {}, C: {}]", stats.num_shaders_errors, stats.num_shaders_skipped, stats.num_shaders_compiled);
        }

        let cpu_command_buffer_record_duration_ms = self.last_frame_cpu_cmd_record_duration.as_micros() as f32 / 1000.0f32;
        let cpu_fence_wait_duration_ms = wait_fence_duration.as_micros() as f32 / 1000.0f32;
        let cpu_acquire_swapchain_duration_ms = acquire_swapchain_duration.as_micros() as f32 / 1000.0f32;
        
        
        dbgtext_writeln!(&mut self.debug_text, "Avg. CPU delta: {:.2}ms", delta*1000f32);
        dbgtext_writeln!(&mut self.debug_text, "Avg. CPU command buffer record duration: {:.2}ms", self.stats_tracker.record("cpu-1", cpu_command_buffer_record_duration_ms));
        dbgtext_writeln!(&mut self.debug_text, "Avg. CPU fence wait duration: {:.2}ms", self.stats_tracker.record("cpu-2", cpu_fence_wait_duration_ms));
        dbgtext_writeln!(&mut self.debug_text, "Avg. CPU fence acquire swapchain duration: {:.2}ms", self.stats_tracker.record("cpu-3", cpu_acquire_swapchain_duration_ms));

        dbgtext_writeln!(&mut self.debug_text, "largest scratch buffer allocation: {}", ByteSize::b(scratch_buffer.stats.largest_allocation_ever as u64).display());
        dbgtext_writeln!(&mut self.debug_text, "last-frame scratch buffer size: {}", ByteSize::b(scratch_buffer.stats.last_frame_allocation_size as u64).display());

        // hi

        // self.stats.add_to_debug_text(&mut self. debug_text);
        if let Some(queries_data) = query_pools.queries_data.as_ref() {
            let mut sorted_by_task_index = queries_data.regions.iter().collect::<Vec<(&String, &crate::query_pools::Region)>>();
            sorted_by_task_index.sort_by_cached_key(|(_, r)| r.start_query_index);
            
            for (debug_name, region) in sorted_by_task_index.iter() {
                dbgtext_writeln!(&mut self.debug_text, "{} : {:.2}ms", debug_name, region.get_average_in_ms());
            }
        }

        dbgtext_writeln!(&mut self.debug_text, "pos: {:.2}", self.camera.position);
        dbgtext_writeln!(&mut self.debug_text, "debug type: {}", self.debug_type);
        dbgtext_writeln!(&mut self.debug_text, "click type: {}", self.click_type);
        dbgtext_writeln!(&mut self.debug_text, "toggles bitmask: {:#032b}", self.toggles_bitmask);
        dbgtext_writeln!(&mut self.debug_text, "wireframe: {}", self.wireframe);
        dbgtext_writeln!(&mut self.debug_text, "updating frustum: {}", self.camera.update_frustum);

        let report = self.context.allocator.lock().unwrap().generate_report();
        let capacity_bytes = ByteSize::b(report.total_capacity_bytes).display().iec();
        let allocated_bytes = ByteSize::b(report.total_allocated_bytes).display().iec();
        dbgtext_writeln!(&mut self.debug_text, "reserved bytes: {}", capacity_bytes);
        dbgtext_writeln!(&mut self.debug_text, "allocated bytes: {}", allocated_bytes);

        let terrain_stats = self.terrain.stats();

        dbgtext_writeln!(&mut self.debug_text, "chunks: {}", terrain_stats.num_chunks);
        dbgtext_writeln!(&mut self.debug_text, "nodes: {}", terrain_stats.num_nodes);
        dbgtext_writeln!(&mut self.debug_text, "requested: {}", terrain_stats.num_chunks_requested);
        dbgtext_writeln!(&mut self.debug_text, "to remove: {}", terrain_stats.num_chunks_to_remove);

        dbgtext_writeln!(&mut self.debug_text, "vertex sub-allocator: {}", terrain_stats.persistent_renderer_stats.vertices_sub_buffer_allocator_stats);
        dbgtext_writeln!(&mut self.debug_text, "index sub-allocator: {}", terrain_stats.persistent_renderer_stats.indices_sub_buffer_allocator_stats);

        dbgtext_writeln!(&mut self.debug_text, "sparse vertex buffer: {}", terrain_stats.persistent_renderer_stats.vertices_sparse_buffer_stats);
        dbgtext_writeln!(&mut self.debug_text, "sparse normals buffer: {}", terrain_stats.persistent_renderer_stats.normals_sparse_buffer_stats);
        dbgtext_writeln!(&mut self.debug_text, "sparse index buffer: {}", terrain_stats.persistent_renderer_stats.indices_sparse_buffer_stats);
                
        self.debug_text.update_debug_text(device, cmd);        

        let gpu_material_data = self.materials.iter().map(GpuMaterialInfo::from_material).collect::<Vec<_>>();
        buffer::write_with_scratch_buffer(&self.context, cmd, scratch_buffer, cast_slice(&gpu_material_data), self.materials_buffer.buffer, 0);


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

        let shadow_size = 5000f32;

        let shadow_orthographic_projection = vek::Mat4::orthographic_rh_no(vek::FrustumPlanes {
            left: -shadow_size,
            right: shadow_size,
            bottom: -shadow_size,
            top: shadow_size,
            near: -10000f32,
            far: 10000f32,
        });

        let shadow_view_projection: vek::Mat4<f32> = vek::Mat4::look_at_rh(vek::Vec3::<f32>::zero(), self.sun, vek::Vec3::<f32>::unit_y());
    
        let shadow_matrix = shadow_orthographic_projection * shadow_view_projection;
        

        let uniform_per_frame_data = pipeline::PerFrameUniformData {
            view_matrix: self.camera.view_matrix,
            projection_matrix: self.camera.proj_matrix,
            view_projection_matrix: self.camera.proj_matrix * self.camera.view_matrix,
            inv_view_matrix: self.camera.view_matrix.inverted(),
            inv_projection_matrix: self.camera.proj_matrix.inverted(),
            shadow_matrix,
            inv_shadow_matrix: shadow_matrix.inverted(),
            screen_resolution: size_f32,
            position: self.camera.position.with_w(0f32),
            forward: self.camera.forward().with_w(0f32),
            
            sun: self.sun.normalized().with_w(0f32),
            camera_frustum_planes: self.camera.camera_frustum_planes,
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

        self.terrain.stuff(self.player.current_state.position);
        self.terrain.frame(&ctx, &mut self.physics_world, timeline_semaphore, scratch_buffer, cmd, chunk_generation, &self.context.compute_pipelines);

        let mut task_graph = crate::task_graph::TaskGraph::default();

        let virtual_ambient_skybox_resource = VirtualImage("ambient-skybox");
        let virtual_skybox_resource = VirtualImage("skybox");
        let virtual_clouds_resource = VirtualImage("clouds");

        let virtual_rendered_image = VirtualImage("rendered");
        let virtual_rendered_bloom = VirtualImage("bloom");
        let virtual_clouds_render_target = VirtualImage("clouds-render-target");
        let virtual_baked_clouds_image = VirtualImage("baked-clouds");
        let virtual_clouds_shadow_map_image = VirtualImage("clouds-shadow-map");
        
        let virtual_depth_image = VirtualImage("depth");

        let virtual_swapchain = VirtualImage("swapchain");

        task_graph.add(ComputeTaskBuilder::new()
            .write(virtual_skybox_resource)
            .write(virtual_clouds_resource)
            .debug_name("clouds & skybox")
            .set_function(|ctx, fif, virtualized, _| unsafe {
                ctx.device.cmd_bind_pipeline(
                    fif.cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    ctx.compute_pipelines[COMPUTE_SKY][WRITE_CLOUDS_ENTRY_POINT],
                );
            
                ctx.device.cmd_dispatch(fif.cmd, skybox::CLOUDS_RESOLUTION.div_ceil(8), skybox::CLOUDS_RESOLUTION.div_ceil(8), 1);
            
                ctx.device.cmd_bind_pipeline(
                    fif.cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    ctx.compute_pipelines[COMPUTE_SKY][WRITE_SKYBOX_ENTRY_POINT]
                );
            
                ctx.device.cmd_dispatch(fif.cmd, skybox::SKYBOX_RESOLUTION.div_ceil(8), skybox::SKYBOX_RESOLUTION.div_ceil(8), 6);

            })
            .dispatch()
        );

        task_graph.add(ComputeTaskBuilder::new()
            .write(virtual_baked_clouds_image)
            .debug_name("bake volumetric clouds")
            .set_function(move |ctx, fif, virtualized, _| unsafe {
                ctx.device.cmd_bind_pipeline(
                    fif.cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    ctx.compute_pipelines[COMPUTE_FULLSCREEN_CLOUDS]["bake"],
                );

                ctx.device.cmd_dispatch(
                    fif.cmd,
                    crate::skybox::BAKED_CLOUDS_RESOLUTION.div_ceil(4),
                    crate::skybox::BAKED_CLOUDS_RESOLUTION.div_ceil(4),
                    crate::skybox::BAKED_CLOUDS_RESOLUTION.div_ceil(4)
                );
            
            })
            .dispatch()
        );


        // self.device.cmd_write_timestamp2(cmd, vk::PipelineStageFlags2::ALL_COMMANDS, query_pool, query_pool_statistics::ENTIRE_FRAME_QUERY_START);
        
        // self.device.cmd_write_timestamp2(cmd, vk::PipelineStageFlags2::ALL_COMMANDS, query_pool, query_pool_statistics::SKYBOX_PASS_TO_SDF_PASS_QUERY);

        let skybox_subresource_range = vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .level_count(1)
            .layer_count(6);
        let clouds_subresource_range = vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .level_count(1)
            .layer_count(1);
        

        task_graph.add(ComputeTaskBuilder::new()
            .read(virtual_skybox_resource)
            .write(virtual_ambient_skybox_resource)
            .debug_name("skybox ambient blur")
            .set_function(|ctx, fif, virtualized, _| unsafe {
                ctx.device.cmd_bind_pipeline(
                    fif.cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    ctx.compute_pipelines[COMPUTE_SKY][BLUR_AMBIENT_SKYBOX_ENTRY_POINT]
                );

                ctx.device.cmd_dispatch(fif.cmd, skybox::AMBIENT_SKYBOX_RESOLUTION, skybox::AMBIENT_SKYBOX_RESOLUTION, 6);
            })
            .dispatch()
        );

        let sun = self.sun;
        task_graph.add(ComputeTaskBuilder::new()
            .write(virtual_clouds_shadow_map_image)
            .read(virtual_baked_clouds_image)
            .debug_name("volumetric clouds shadow-map pass")
            .set_function(move |ctx, fif, virtualized, _| unsafe {
                ctx.device.cmd_bind_pipeline(
                    fif.cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    ctx.compute_pipelines[COMPUTE_FULLSCREEN_CLOUDS]["shadow"],
                );

                let group_size = 4;
                ctx.device.cmd_dispatch(fif.cmd, crate::skybox::SHADOW_CLOUD_MAP_RESOLUTION.div_ceil(group_size), crate::skybox::SHADOW_CLOUD_MAP_RESOLUTION.div_ceil(group_size), 1);
            
            })
            .dispatch()
        );


        let left = self.input.get_button(Button::Mouse(MouseButton::Left)).pressed();
        if left {
            self.terrain.edit(self.player.current_state.position);
        }

        let debug_type = self.debug_type;

        for model in self.models.iter_mut() {
            model.compute_matrices();
        }

        let graphics_task = crate::task_graph::GraphicsTaskBuilder::new()
            .shader_read(virtual_ambient_skybox_resource)
            .shader_read(virtual_clouds_resource)
            .shader_read(virtual_skybox_resource)
            .shader_read(virtual_clouds_shadow_map_image)
            .attachment_write(virtual_rendered_image, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .attachment_write(virtual_depth_image, vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
            .debug_name("opaque pass")
            .set_function(move |ctx, fif, virtualized, user: &InternalApp| unsafe {
                let viewport = vk::Viewport::default().height(size.y as f32).width(size.x as f32).x(0f32).y(0f32).min_depth(0f32).max_depth(1f32);
                let render_area = vk::Rect2D::default().extent(vk::Extent2D::default().width(size.x).height(size.y));

                let (_, rendered_image_view) = virtualized.get_image(virtual_rendered_image);
                let (_, rendered_depth_image_image_view) = virtualized.get_image(virtual_depth_image);
                
                let color_attachment = vk::RenderingAttachmentInfo::default()
                    .clear_value(vk::ClearValue { color: vk::ClearColorValue { float32: [0f32; 4] } })
                    .load_op(vk::AttachmentLoadOp::DONT_CARE)
                    .store_op(vk::AttachmentStoreOp::STORE)
                    .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                    .image_view(rendered_image_view);
                let depth_attachment = vk::RenderingAttachmentInfo::default()
                    .clear_value(vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth: 1f32, stencil: 0 } })
                    .load_op(vk::AttachmentLoadOp::CLEAR)
                    .store_op(vk::AttachmentStoreOp::STORE)
                    .image_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
                    .image_view(rendered_depth_image_image_view);
                let color_attachments = [color_attachment];
                let rendering_info = vk::RenderingInfo::default()
                    .color_attachments(&color_attachments)
                    .depth_attachment(&depth_attachment)
                    .layer_count(1)
                    .render_area(render_area)
                    .view_mask(0);

                ctx.device.cmd_set_viewport(cmd, 0, &[viewport]);
                ctx.device.cmd_set_scissor(cmd, 0, &[render_area]);

                ctx.device.cmd_begin_rendering(cmd, &rendering_info);

                // render background skybox and clouds
                ctx.device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, *ctx.graphics_pipelines[RASTERIZED_SKY]);
                ctx.extended_dynamic_state3_device.cmd_set_polygon_mode(cmd, vk::PolygonMode::FILL);
                ctx.device.cmd_draw(cmd, 6, 1, 0, 0);


                let polygon_mode = match debug_type {
                    1 => vk::PolygonMode::LINE,
                    2 => vk::PolygonMode::POINT,
                    _ => vk::PolygonMode::FILL,
                };

                /*
                // render objs using mesh shaders (passthrough) 
                self.context.device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, *self.graphics_pipelines[RASTERIZED_MS_PASSTHROUGH_SPV]);
                self.extended_dynamic_state3_device.cmd_set_polygon_mode(cmd, if self.wireframe { vk::PolygonMode::LINE } else { vk::PolygonMode::FILL });
                let triangle_count = self.index_count / 3;
                self.context.device.cmd_push_constants(cmd, self.context.main_pipeline_layout, vk::ShaderStageFlagBits::ALL, 0, bytemuck::bytes_of(&triangle_count));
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
                            self.context.device.cmd_push_constants(cmd, self.context.main_pipeline_layout, vk::ShaderStageFlagBits::ALL, 0, bytemuck::bytes_of(&pc));
                            self.mesh_shader_device.cmd_draw_mesh_tasks(cmd,  8, 8, 8);
                        }
                    }
                }
                */

                // render grass
                ctx.device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, *ctx.graphics_pipelines[RASTERIZED_MS_GENERATED_GRASS_SPV]);
                ctx.extended_dynamic_state3_device.cmd_set_polygon_mode(cmd, if user.wireframe { vk::PolygonMode::LINE } else { vk::PolygonMode::FILL });
                ctx.mesh_shader_device.cmd_draw_mesh_tasks(cmd,  16, 16, 1);
            
                ctx.extended_dynamic_state3_device.cmd_set_polygon_mode(cmd, polygon_mode);

                // render models
                ctx.device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, *ctx.graphics_pipelines[RASTERIZED]);
                for model in user.models.iter() {
                    model.render(cmd, &ctx.device, ctx.main_pipeline_layout);
                }
                
                /*
                ctx.device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, *ctx.graphics_pipelines[RASTERIZED_INSTANCED]);
                let model = self.models.last().unwrap();
            
                let mut instances: Vec<vek::Vec3<f32>> = vec![];

                for x in 0..64 {
                    for y in 0..64 {
                        instances.push(vek::Vec3::new(x as f32 * -2f32, 15f32, -y as f32 * 2f32));
                    }
                } 
                model.render_instanced(cmd, &self.context.device, self.context.main_pipeline_layout, &instances, scratch_buffer);
                */

                let model = user.models.last().unwrap();

                /*
                // render car
                model.render_at(cmd, &ctx.device, ctx.main_pipeline_layout, &user.materials, (user.player.interpolated_state.position, user.player.interpolated_state.rotation), 1.0);
                    
                // render car wheels
                for crate::vehicle::WheelState { position, rotation } in &user.player.interpolated_state.wheels {
                    let base = user.player.interpolated_state.rotation;
                    let local = vek::Quaternion::<f32>::rotation_z(-rotation);
                    model.render_at(cmd, &ctx.device, ctx.main_pipeline_layout, &user.materials, (*position, base * local), 0.45);
                }
                */
            
                
                ctx.device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, *ctx.graphics_pipelines[RASTERIZED_CHUNKS]);
                user.terrain.render_all_chunks(ctx, cmd, &mut fif.scratch_buffer, &user.materials);
                
                ctx.device.cmd_end_rendering(cmd);
            });
        task_graph.add(graphics_task.dispatch());

        task_graph.add(ComputeTaskBuilder::new()
            .write(virtual_clouds_render_target)
            .read(virtual_baked_clouds_image)
            .read(virtual_ambient_skybox_resource)
            .read(virtual_depth_image)
            .debug_name("volumetric clouds pass")
            .set_function(move |ctx, fif, virtualized, _| unsafe {
                ctx.device.cmd_bind_pipeline(
                    fif.cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    ctx.compute_pipelines[COMPUTE_FULLSCREEN_CLOUDS]["main"],
                );

                let factor = crate::render_targets_data::CLOUDS_IMAGE_DOWNSCALE_FACTOR;
                let group_size = 4;
            
                ctx.device.cmd_dispatch(fif.cmd, (size.x / factor).div_ceil(group_size), (size.y / factor).div_ceil(group_size), 1);
            
            })
            .dispatch()
        );

        
        task_graph.add(ComputeTaskBuilder::new()
            .read(virtual_rendered_image)
            .read(virtual_clouds_render_target)
            .write(virtual_rendered_image)
            .debug_name("compose pre-bloom")
            .set_function(move |ctx, fif, virtualized, _| unsafe {
                ctx.device.cmd_bind_pipeline(
                    fif.cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    ctx.compute_pipelines[COMPUTE_POST_PROCESS][COMPOSITING_ENTRY_POINT]
                );

                ctx.device.cmd_dispatch(fif.cmd, size.x.div_ceil(8), size.y.div_ceil(8), 1);
            })
            .dispatch()
        );


        let bloom_image_mip_count = self.render_targets.bloom_image.mip_views.as_ref().unwrap().len() as u32;
        let bloom_pass = ComputeTaskBuilder::new()
            .read(virtual_rendered_image)
            .write(virtual_rendered_bloom)
            .debug_name("bloom pass")
            .set_function(move |ctx, fif, virtualized, _| unsafe {

                let (bloom_image, _) = virtualized.get_image(virtual_rendered_bloom);
                

                #[derive(Debug, Clone, Copy, Pod, Zeroable)]
                #[repr(C)]
                struct BloomPushConstantData {
                    previous_bloom_size: vek::Vec2<f32>,
                    src_sampled_img_idx: u32,
                    dst_storage_img_idx: u32,
                }
            

                // self.context.device.cmd_write_timestamp2(cmd, vk::PipelineStageFlags2::ALL_COMMANDS, query_pool, query_pool_statistics::MAIN_FRAME_TO_POST_PROCESS_QUERY);
            
                // execute bloom downsample passes
                ctx.device.cmd_bind_pipeline(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    ctx.compute_pipelines[COMPUTE_POST_PROCESS][BLOOM_DOWNSAMPLE_ENTRY_POINT],
                );
            
                // there is no need to go down to the largest mip since we will be sampling from a smaller mip anyways
                let minimum_upsampling_mip = 2; 

                for mip in 0..(bloom_image_mip_count-1) {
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
                            .image(bloom_image)
                            .subresource_range(previous_mip_level_subresource_range);
                        let barriers = [previous_mip_image_memory_barrier];
                        let dep = vk::DependencyInfo::default().image_memory_barriers(&barriers);
                        ctx.device.cmd_pipeline_barrier2(cmd, &dep);
                    }


                    let previous_mip_size = size / (1 << (mip)); // larger mip
                    let next_mip_size = size / (1 << (mip+1)); // smaller mip
                
                    let downsample_dispatch_push_constants = BloomPushConstantData {
                        previous_bloom_size: previous_mip_size.as_::<f32>(),
                        src_sampled_img_idx: if mip == 0 { rendered_image_sampler_index } else { mip + bloom_sampled_images_specific_mip_image_views_start_index },
                        dst_storage_img_idx: mip + bloom_storage_images_start_index + 1,
                    };
                
                    //log::info!("{:?}", downsample_dispatch_push_constants);
                
                    ctx.device.cmd_push_constants(cmd, ctx.main_pipeline_layout, vk::ShaderStageFlags::ALL, 0, bytemuck::bytes_of(&downsample_dispatch_push_constants));
                    ctx.device.cmd_dispatch(cmd, next_mip_size.x.div_ceil(8), next_mip_size.y.div_ceil(8), 1);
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
                    .image(bloom_image)
                    .subresource_range(vk::ImageSubresourceRange::default().level_count(vk::REMAINING_MIP_LEVELS).layer_count(1).aspect_mask(vk::ImageAspectFlags::COLOR).base_mip_level(0).base_array_layer(0));
                let image_memory_barriers = [full_passes_bloom];
                let dep = vk::DependencyInfo::default().image_memory_barriers(&image_memory_barriers);
                ctx.device.cmd_pipeline_barrier2(cmd, &dep);
            
                // execute bloom upsample passes
                ctx.device.cmd_bind_pipeline(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    ctx.compute_pipelines[COMPUTE_POST_PROCESS][BLOOM_UPSAMPLE_ENTRY_POINT],
                );
            
                for mip in (minimum_upsampling_mip..(bloom_image_mip_count - 1)).rev() {
                    // no need to pipeline barrier for the very first pass (we did a full pipeline barrier for the entire bloom image right before this)
                    if mip != bloom_image_mip_count - 2 {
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
                            .image(bloom_image)
                            .subresource_range(previous_mip_level_subresource_range);
                        let barriers = [previous_mip_image_memory_barrier];
                        let dep = vk::DependencyInfo::default().image_memory_barriers(&barriers);
                        ctx.device.cmd_pipeline_barrier2(cmd, &dep);
                    }


                    let previous_mip_size = size / (1 << (mip+1)); // smaller mip
                    let next_mip_size = size / (1 << (mip)); // larger mip
                
                    let upsample_dispatch_push_constants = BloomPushConstantData {
                        previous_bloom_size: previous_mip_size.as_::<f32>(),
                        src_sampled_img_idx: mip + bloom_sampled_images_specific_mip_image_views_start_index + 1,
                        dst_storage_img_idx: mip + bloom_storage_images_start_index,
                    };
                
                    //log::info!("{:?}", upsample_dispatch_push_constants);
                
                    ctx.device.cmd_push_constants(cmd, ctx.main_pipeline_layout, vk::ShaderStageFlags::ALL, 0, bytemuck::bytes_of(&upsample_dispatch_push_constants));
                    ctx.device.cmd_dispatch(cmd, next_mip_size.x.div_ceil(8), next_mip_size.y.div_ceil(8), 1);
                }


            }).dispatch();

        if (self.wireframe) {
            task_graph.add(bloom_pass);
        } else {
            task_graph.add(crate::task_graph::TransferTaskBuilder::clear_image(virtual_rendered_bloom));
        }

        let post_process_pass = ComputeTaskBuilder::new()
            .read(virtual_rendered_bloom)
            .read(virtual_rendered_image)            
            .write(virtual_swapchain)
            .debug_name("post-process pass")
            .set_function(move |ctx, fif, virtualized, _| unsafe {
                let cmd = fif.cmd;

                ctx.device.cmd_bind_pipeline(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    ctx.compute_pipelines[COMPUTE_POST_PROCESS][WRITE_SWAPCHAIN_IMAGE_ENTRY_POINT],
                );
            
                // have to re-push the constants since the bloom passes have their own constants
                ctx.device.cmd_push_constants(
                    cmd,
                    ctx.main_pipeline_layout,
                    vk::ShaderStageFlags::ALL,
                    0,
                    bytes_of(&push_constants)
                );
            
                ctx.device.cmd_dispatch(cmd, window_size_no_downscale.x.div_ceil(8), window_size_no_downscale.y.div_ceil(8), 1);
            }).dispatch();
        task_graph.add(post_process_pass);

        task_graph.add(crate::task_graph::PresentTaskBuilder::present(virtual_swapchain));
        
        drop(chunk_generation);
        drop(scratch_buffer);
        
        
        let compiled = task_graph.compile();

        // compiled.debug();

        let virtual_buffers = HashMap::new();
        let mut virtual_images = HashMap::<VirtualImage, crate::task_graph::PhysicalImage>::new();
        virtual_images.insert(virtual_baked_clouds_image, self.skybox.baked_clouds_image.to_physical_image());
        virtual_images.insert(virtual_clouds_shadow_map_image, self.skybox.shadow_cloud_map_image.to_physical_image());
        
        virtual_images.insert(virtual_clouds_resource, crate::task_graph::PhysicalImage { image: self.skybox.clouds_image.image, subresource_range: clouds_subresource_range, image_view: self.skybox.clouds_image_view });
        virtual_images.insert(virtual_skybox_resource, crate::task_graph::PhysicalImage { image: self.skybox.skybox_image.image, subresource_range: skybox_subresource_range, image_view: self.skybox.skybox_image_view });
        virtual_images.insert(virtual_ambient_skybox_resource, crate::task_graph::PhysicalImage { image: self.skybox.ambient_skybox_image.image, subresource_range: skybox_subresource_range, image_view: self.skybox.ambient_skybox_image_view });
        
        virtual_images.insert(virtual_rendered_image, self.render_targets.rendered_image.to_physical_image());
        virtual_images.insert(virtual_clouds_render_target, self.render_targets.clouds_image.to_physical_image());
        virtual_images.insert(virtual_depth_image, self.render_targets.rendered_depth.to_physical_image());
        
        virtual_images.insert(virtual_rendered_bloom, self.render_targets.bloom_image.to_physical_image());
        
        virtual_images.insert(virtual_swapchain, crate::task_graph::PhysicalImage { image: swapchain_image, subresource_range: subresource_range, image_view: swapchain_image_view });
        
        compiled.execute(virtual_buffers, virtual_images, &self.context, &mut per_frame_data, &self);


        self.context.device.end_command_buffer(per_frame_data.cmd).unwrap();
        let now = Instant::now();
        self.last_frame_cpu_cmd_record_duration = now - cpu_cmd_record_start;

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

        for frame_in_flight in self.context.frames_in_flight.iter_mut() {
            let per_frame_data = frame_in_flight.as_mut().unwrap();

            let chunk_generation = per_frame_data.other_data.remove(&TypeId::of::<crate::terrain::PerFrameChunkGenerationData>()).unwrap();
            let chunk_generation = chunk_generation.downcast::<crate::terrain::PerFrameChunkGenerationData>().unwrap();
            chunk_generation.destroy(&self.context.device, self.context.pool, &mut allocator);
        }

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
        scene::VXGI_TEXTURE_SIZE,
        crate::render_targets_data::CLOUDS_IMAGE_DOWNSCALE_FACTOR,
    ];
    
    let settings = vec![pipeline::PipelineCreateSettings {
        pipeline_debug_name: "post process compute pipeline",
        wtf_kind_of_pipeline_is_this: pipeline::PipelineCreateType::Compute { entry_points: &[WRITE_SWAPCHAIN_IMAGE_ENTRY_POINT, BLOOM_DOWNSAMPLE_ENTRY_POINT, BLOOM_UPSAMPLE_ENTRY_POINT, COMPOSITING_ENTRY_POINT] },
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
    }, pipeline::PipelineCreateSettings {
        pipeline_debug_name: "clouds fullscreen",
        wtf_kind_of_pipeline_is_this: pipeline::PipelineCreateType::Compute { entry_points: &["main", "bake", "shadow"] },
        spec_constants: Some(spec_constants.clone()),
        file_name_without_extension: COMPUTE_FULLSCREEN_CLOUDS,
    }];

    settings
}