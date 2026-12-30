use lye::TaggedStructure;
use lye::vk;
use rayon::iter::ParallelIterator;
use smallvec::SmallVec;
use crate::pipeline::ComputePipelines;
use crate::pipeline::GraphicsPipelines;
use crate::scene;
use crate::submission_slot::SubmissionContainer;
use crate::texture_3d;
use crate::debug_text;
use crate::input::Button;
use crate::input::Input;
use crate::material::Material;
use crate::submission_slot;
use crate::physical_device::PhysicalDeviceAndScore;
use crate::samplers;
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::Mutex;
use std::time::Instant;
use winit::window::Window;

use crate::swapchain;
use crate::pipeline;
use crate::instance;
use crate::physical_device;
use crate::device;
use crate::debug;
use crate::others;
use crate::submission_slot::SubmissionSlot;

pub type GraphicsContext = InnerGraphicsContext;

pub struct ContextSettings {
    pub log_alloc_leaks_on_shutdown: bool,

    // TODO: this represents the pipelines that must compiled, so ideally, don't need to specify this at the start; should be able to create pipelines whenever needed 
    pub pipeline_settings: Vec<pipeline::PipelineCreateSettings>,
    pub frames_in_flight: u32,
}

impl ContextSettings {
    fn testing() -> ContextSettings {
        Self {
            log_alloc_leaks_on_shutdown: true,
            pipeline_settings: vec![],
            frames_in_flight: 3
        }
    }
}

impl Default for ContextSettings {
    fn default() -> Self {
        Self {
            log_alloc_leaks_on_shutdown: false,
            pipeline_settings: vec![],
            frames_in_flight: 3
        }
    }
}

pub struct DedicatedQueueFamilyContext {
    pub queue_family_index: u32,
    pub queue: vk::Queue,
    pub command_pool: vk::CommandPool,
}

pub struct SurfaceSwapchainContext {
    window: Arc<Window>,
    surface_loader: lye::khr::surface::Instance,
    surface_khr: vk::SurfaceKHR,
    swapchain_format: vk::Format,
    swapchain_loader: lye::khr::swapchain::Device,
    swapchain: vk::SwapchainKHR,
    swapchain_images: Vec<vk::Image>,
    swapchain_image_views: Vec<vk::ImageView>,
    render_finished_semaphores: SmallVec<[vk::Semaphore; swapchain::SWAPCHAIN_IMAGES]>,
}


pub struct FrameInFlightAcquireInfo {
    pub per_frame_data: submission_slot::SubmissionSlot,
    pub wait_fence_duration: std::time::Duration,
}

pub struct FrameInFlightPresentInfo {
    pub per_frame_data: submission_slot::SubmissionSlot,
}

pub struct SwapchainAcquireInfo {
    pub swapchain_image: vk::Image,
    pub swapchain_image_view: vk::ImageView,
    pub render_finished_semaphore: vk::Semaphore,
    pub acquired_swapchain_image_index: usize,
    pub per_frame_data: submission_slot::SubmissionSlot,
    pub acquire_swapchain_duration: std::time::Duration,
    pub wait_fence_duration: std::time::Duration,
}

pub struct SwapchainPresentInfo {
    pub render_finished_semaphore: vk::Semaphore,
    pub per_frame_data: submission_slot::SubmissionSlot,
    pub acquired_swapchain_image_index: usize,
}


// SAFETY: the end-user MUST make sure that all resources are dropped before the graphics context is dropped, otherwise resources will be leaked
// the user will be responsible for making sure that resources only live for as long as the context, we could make this a requirement using lifetimes, but since we are using one global graphics context ('static), that defeats the point
// we don't want to clutter the entire app with lifetimes for each resource 
// TODO: use allocation function callback to keep track of leaked Vulkan objects
pub struct InnerGraphicsContext {
    pub entry: lye::Entry,
    pub device: lye::Device,
    pub pool: vk::CommandPool,
    
    
    pub queue: vk::Queue,
    pub queue_family_index: u32,

    pub dedicated_compute_queue_context: Option<DedicatedQueueFamilyContext>,
    pub dedicated_transfer_queue_context: Option<DedicatedQueueFamilyContext>,

    pub dedicated_compute_submission_slots: Option<SubmissionContainer>,
    pub dedicated_transfer_submission_slots: Option<SubmissionContainer>,

    pub mesh_shader_device: lye::ext::mesh_shader::Device,
    pub extended_dynamic_state3_device: lye::ext::extended_dynamic_state3::Device,
    pub acceleration_structure_device: lye::khr::acceleration_structure::Device,
    pub host_image_copy_device: lye::ext::host_image_copy::Device,
    
    pub allocator: Mutex<gpu_allocator::vulkan::Allocator>,
    pub main_descriptor_set_layout: vk::DescriptorSetLayout,
    pub main_pipeline_layout: vk::PipelineLayout,
    pub descriptor_pool: vk::DescriptorPool,
    
    pub instance: lye::Instance,
    pub physical_device: vk::PhysicalDevice,
    
    pub debug_marker: debug::DebugMarker,
    pub debug_messenger: Option<(
        lye::ext::debug_utils::Instance,
        vk::DebugUtilsMessengerEXT
    )>,

    pub samplers: samplers::Samplers,

    pub surface_swapchain: Option<SurfaceSwapchainContext>,
    
    pub graphics_submission_slots: SubmissionContainer,
        
    pub graphics_pipelines: GraphicsPipelines,
    pub compute_pipelines: ComputePipelines,
    pub recompiler: pipeline::DedicatedPipelineRecompiler,
    
    pub timestamp_period: f32,    
}

pub struct SurfaceSettings {
    pub raw_display_handle: raw_window_handle::RawDisplayHandle,
    pub window: Arc<Window>
}

impl InnerGraphicsContext {
    pub unsafe fn new(
        surface_settings: Option<SurfaceSettings>,
        context_settings: ContextSettings
    ) -> Self {
        let entry = lye::Entry::load().unwrap();

        #[cfg(debug_assertions)]
        let running_cfg_debug_assertions = true;

        #[cfg(not(debug_assertions))]
        let running_cfg_debug_assertions = false;

        let debug_stuff = running_cfg_debug_assertions;
        let instance = instance::create_instance(&entry, surface_settings.as_ref().map(|surface_settings| surface_settings.raw_display_handle), debug_stuff);
        log::info!("created instance");
        let debug_messenger = debug::create_debug_messenger(&entry, &instance, debug_stuff).inspect(|_x| {
            log::info!("created debug utils messenger");
        });


        let surface_data = surface_settings.as_ref().map(|surface_settings| {
            log::info!("created surface");
            others::create_surface(&instance, &entry, &surface_settings.window)
        });

        let mut physical_device_candidates = instance
            .enumerate_physical_devices()
            .unwrap()
            .into_iter()
            .filter_map(|physical_device| {
                physical_device::get_physical_device_score(
                    physical_device,
                    &instance,
                    &surface_data
                )
            })
            .collect::<Vec<PhysicalDeviceAndScore>>();
        physical_device_candidates.sort_by_key(|tmp| tmp.score);

        if physical_device_candidates.is_empty() {
            log::error!("no physical device was chosen!");
            panic!();
        }
        
        let PhysicalDeviceAndScore {
            physical_device,
            intermediates,
            ..
        } = physical_device_candidates.pop().unwrap();

        let mut physical_device_properties = vk::PhysicalDeviceProperties2::default();
        instance.get_physical_device_properties2(physical_device, &mut physical_device_properties);
        let physical_device_name = physical_device_properties.properties.device_name_as_c_str().unwrap().to_str().unwrap();

        log::info!("selected physical device \"{}\"", physical_device_name);

        let (device, data) = device::create_device_and_queues(
            &instance,
            physical_device,
            &surface_data,
            intermediates,
        );

        let device::QueueFamilyAndQueue { queue, family: queue_family_index } = data.main;
        let dedicated_compute_queue_context = data.compute.map(|queue_family_and_queue| unsafe {
            let pool_create_info = vk::CommandPoolCreateInfo::default()
                .queue_family_index(queue_family_and_queue.family)
                .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
            let command_pool = device.create_command_pool(&pool_create_info, None).unwrap();
            log::info!("created cmd pool");
            
            DedicatedQueueFamilyContext {
                queue_family_index: queue_family_and_queue.family,
                queue: queue_family_and_queue.queue,
                command_pool,
            }
        });

        let dedicated_transfer_queue_context = data.transfer.map(|queue_family_and_queue| unsafe {
            let pool_create_info = vk::CommandPoolCreateInfo::default()
                .queue_family_index(queue_family_and_queue.family)
                .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
            let command_pool = device.create_command_pool(&pool_create_info, None).unwrap();
            log::info!("created cmd pool");
            
            DedicatedQueueFamilyContext {
                queue_family_index: queue_family_and_queue.family,
                queue: queue_family_and_queue.queue,
                command_pool,
            }
        });
        

        log::info!("created device and fetched main queue");

        let mesh_shader_device = lye::ext::mesh_shader::Device::load(&instance, &device);
        let extended_dynamic_state3_device = lye::ext::extended_dynamic_state3::Device::load(&instance, &device);
        let acceleration_structure_device = lye::khr::acceleration_structure::Device::load(&instance, &device);
        let host_image_copy_device = lye::ext::host_image_copy::Device::load(&instance, &device);

        let debug_marker = debug_messenger.is_some().then(|| {
            let device = debug::create_debug_marker(&instance, &device);
            log::info!("created debug marker object");
            device
        });

        let allocator =
            gpu_allocator::vulkan::Allocator::new(&gpu_allocator::vulkan::AllocatorCreateDesc {
                instance: instance.clone(),
                device: device.clone(),
                physical_device,
                debug_settings: gpu_allocator::AllocatorDebugSettings::default(),
                buffer_device_address: true,
                allocation_sizes: gpu_allocator::AllocationSizes::default(),
            })
            .unwrap();
        log::info!("created gpu allocator");

        let pool_create_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(queue_family_index)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        let command_pool = device.create_command_pool(&pool_create_info, None).unwrap();
        log::info!("created cmd pool");

        let (descriptor_pool, main_descriptor_set_layout) = others::create_descriptor_pool_and_bindless_descriptor_set(&device, &debug_marker);

        let main_pipeline_layout = pipeline::create_bindless_pipeline_layout(&device, &debug_marker, main_descriptor_set_layout);
        log::info!("created bindless pipeline layout");

        let recompilation_context = pipeline::PipelineCompilationContext {
            device: device.clone(),
            debug_marker: debug_marker.clone(),
            main_pipeline_layout,
        };

        let settings = context_settings.pipeline_settings;
        let mut recompiler = pipeline::spool_up_dedicated_compilation_thread(settings, recompilation_context);
        recompiler.request(true);

        let samplers = samplers::Samplers::create_samplers(&device);
        log::info!("created samplers");        

        let allocator = Mutex::new(allocator);
        
        let frames_in_flight = context_settings.frames_in_flight as usize;
        let create_present_complete_semaphore = surface_data.is_some();
        let graphics_submission_slots = crate::submission_slot::create_submission_container(
            &device,
            &debug_marker,
            command_pool,
            descriptor_pool,
            main_descriptor_set_layout,
            &allocator,
            frames_in_flight,
            true,
            queue,
            queue_family_index,
        );
        log::info!("created {} frames in flight structures", graphics_submission_slots.slots.len());

        let dedicated_compute_submission_slots = dedicated_compute_queue_context.as_ref().map(|r| {
            crate::submission_slot::create_submission_container(
                &device,
                &debug_marker,
                r.command_pool,
                descriptor_pool,
                main_descriptor_set_layout,
                &allocator,
                3,
                false,
                r.queue,
                r.queue_family_index
            )
        });       
        
        let dedicated_transfer_submission_slots = dedicated_transfer_queue_context.as_ref().map(|r| {
            crate::submission_slot::create_submission_container(
                &device,
                &debug_marker,
                r.command_pool,
                descriptor_pool,
                main_descriptor_set_layout,
                &allocator,
                3,
                false,
                r.queue,
                r.queue_family_index
            )
        });

        let timestamp_period = physical_device_properties.properties.limits.timestamp_period;


        // let tesselation_buffer = tesselation::precompute_tesselation_buffer(&mut ctx);
        // let debug_text = debug_text::DebugText::new(&mut ctx);


        // force to wait for pipeline compilation to finish
        let mut graphics_pipelines: HashMap<&str, pipeline::GenericGraphicsPipeline> = Default::default();
        let mut compute_pipelines: HashMap<&str, pipeline::GenericComputePipeline> = Default::default();
        recompiler.wait(&mut graphics_pipelines, &mut compute_pipelines);

        let surface_swapchain = surface_data.map(|(surface_loader, surface_khr)| {
            let extent = vk::Extent2D {
                width: 800,
                height: 600,
            };

            // let (swapchain_loader, format) = swapchain::create_swapchain_device_find_format(&instance, &surface_loader, surface_khr, physical_device, &device);

            let (swapchain_loader, swapchain, swapchain_images, swapchain_image_views, swapchain_format) = swapchain::create_swapchain(
                &instance,
                &surface_loader,
                surface_khr,
                physical_device,
                &device,
                extent,
                &debug_marker,
                None,
            );
            log::info!("created swapchain with {} images", swapchain_images.len());

            let render_finished_semaphores: SmallVec<[vk::Semaphore; swapchain::SWAPCHAIN_IMAGES]> = (0..swapchain::SWAPCHAIN_IMAGES).into_iter().map(|_| {
                device.create_semaphore(&Default::default(), None).unwrap()
            }).collect::<SmallVec<[vk::Semaphore; swapchain::SWAPCHAIN_IMAGES]>>();
            
            SurfaceSwapchainContext {
                window: surface_settings.as_ref().unwrap().window.clone(),
                render_finished_semaphores,
                surface_loader,
                surface_khr,
                swapchain_format,
                swapchain_loader,
                swapchain,
                swapchain_images,
                swapchain_image_views,
            }
        });

        Self {
            entry,
            device,
            pool: command_pool,
            queue,
            queue_family_index,
            mesh_shader_device,
            extended_dynamic_state3_device,
            acceleration_structure_device,
            host_image_copy_device,
            allocator,
            debug_marker,
            main_descriptor_set_layout,
            main_pipeline_layout,
            descriptor_pool,
            samplers,
            instance,
            physical_device,
            debug_messenger,
            surface_swapchain,
            graphics_pipelines,
            compute_pipelines,
            recompiler,
            timestamp_period,
            graphics_submission_slots,
            dedicated_compute_queue_context,
            dedicated_transfer_queue_context,
            dedicated_compute_submission_slots,
            dedicated_transfer_submission_slots,
        }
    }
}

impl InnerGraphicsContext {
    pub unsafe fn destroy(self) {
        self.device.device_wait_idle().unwrap();

        let mut allocator = self.allocator.lock().unwrap();
        
        for (_, graphic_pipeline) in self.graphics_pipelines {
            graphic_pipeline.destroy(&self.device);
        }
        log::info!("destroyed graphic pipelines");

        for (_, compute_pipeline) in self.compute_pipelines {
            compute_pipeline.destroy(&self.device);
        }
        log::info!("destroyed compute pipelines");
                
        self.graphics_submission_slots.wait_and_destroy(&self.device, self.pool, &mut allocator);

        if let Some(compute) = self.dedicated_compute_submission_slots {
            let dedicated_cmd_pool = self.dedicated_compute_queue_context.unwrap().command_pool;
            compute.wait_and_destroy(&self.device, dedicated_cmd_pool, &mut allocator);
            self.device.destroy_command_pool(dedicated_cmd_pool, None);
        }

        if let Some(transfer) = self.dedicated_transfer_submission_slots {
            let dedicated_cmd_pool = self.dedicated_transfer_queue_context.unwrap().command_pool;
            transfer.wait_and_destroy(&self.device, dedicated_cmd_pool, &mut allocator);
            self.device.destroy_command_pool(dedicated_cmd_pool, None);
        }

        drop(allocator);
        
        

        if let Some(SurfaceSwapchainContext {
            surface_loader,
            surface_khr,
            swapchain_format,
            swapchain_loader,
            swapchain,
            swapchain_images,
            swapchain_image_views,
            render_finished_semaphores,
            ..
        }) = self.surface_swapchain {
            for sem in render_finished_semaphores {
                self.device.destroy_semaphore(sem, None);
            }
            log::info!("destroyed render finished semaphores");

            for swapchain_image_view in swapchain_image_views {
                self.device.destroy_image_view(swapchain_image_view, None);
            }
            swapchain_loader.destroy_swapchain(swapchain, None);
            log::info!("destroyed swapchain");

            surface_loader.destroy_surface(surface_khr, None);
            log::info!("destroyed surface");
        }

        self.samplers.destroy_samplers(&self.device);
        log::info!("destroyed samplers");

        self.device.destroy_command_pool(self.pool, None);
        log::info!("destroyed cmd pool");
        
        self.device.destroy_descriptor_set_layout(self.main_descriptor_set_layout, None);
        log::info!("destroyed bindless descriptor set layout");
        
        self.device.destroy_descriptor_pool(self.descriptor_pool, None);
        log::info!("destroyed descriptor pool");

        self.device.destroy_pipeline_layout(self.main_pipeline_layout, None);
        log::info!("destroyed bindless pipeline layout");

        let allocator = self.allocator.into_inner().unwrap();

        // TODO: check for vulkan object leaks

        drop(allocator);

        self.device.destroy_device(None);
        log::info!("destroyed device");

        if let Some((inst, debug_messenger)) = self.debug_messenger {
            inst.destroy_debug_utils_messenger(debug_messenger, None);
            log::info!("destroyed debug utils messenger");
        }

        self.instance.destroy_instance(None);
        log::info!("destroyed instance");

        drop(self.entry); // DO NOT REMOVE ENTRY FROM STRUCT. NEEDED!!!
        log::info!("everything is done!");
    }

    pub unsafe fn try_recreate_swapchain(&mut self) {
        if let Some(swapchain_surface_data) = self.surface_swapchain.as_mut() {
            let SurfaceSwapchainContext {
                window,
                surface_loader,
                surface_khr,
                swapchain_format,
                swapchain_loader,
                swapchain,
                swapchain_images,
                swapchain_image_views,
                render_finished_semaphores,
            } = swapchain_surface_data;

            let window = window.clone();
            
            log::warn!("recreating swapchain");
            // self.was_resized = false;
            self.device.device_wait_idle().unwrap();

            let width = window.inner_size().width;
            let height = window.inner_size().height;
            
            let extent = vk::Extent2D { width, height };

            // recreate swapchain (pass in old swapchain as well) 
            let (new_swapchain_loader, new_swapchain, new_swapchain_images, new_swapchain_image_views, new_swapchain_format) = swapchain::create_swapchain(
                &self.instance,
                surface_loader,
                *surface_khr,
                self.physical_device,
                &self.device,
                extent,
                &self.debug_marker,
                Some(*swapchain)
            );

            // destroy old swapchain and image views...
            swapchain_loader.destroy_swapchain(*swapchain, None);
            for swapchain_image_view in swapchain_image_views.iter() {
                self.device.destroy_image_view(*swapchain_image_view, None);
            }

            *swapchain_loader = new_swapchain_loader;
            *swapchain_format = new_swapchain_format;
            *swapchain_images = new_swapchain_images;
            *swapchain_image_views = new_swapchain_image_views;
            *swapchain = new_swapchain;

            /*
            let mut tmp = self.allocator.lock().unwrap();
            self.render_targets_data.destroy_rt_images_and_image_views(&self.device, &mut tmp);
            drop(tmp);
            */

            // self.render_targets_data.recreate_rt_images_and_image_views_and_update_descriptor_sets(&mut ctx, extent, self.args.downscale_factor);


            self.graphics_submission_slots.destroy_old_present_complete_semaphore_replace(&self.device);

            for render_finished_semaphore in render_finished_semaphores.iter_mut() {
                self.device.destroy_semaphore(*render_finished_semaphore, None);
                *render_finished_semaphore = self.device.create_semaphore(&Default::default(), None).unwrap();
            }


            self.device.device_wait_idle().unwrap();
        }
    }

    pub unsafe fn acquire(
        &mut self,
        was_resized: &mut bool,
        // mut recreate_swapchain_callback: impl FnOnce(),
        // mut callback: impl FnOnce(),
    ) -> Option<SwapchainAcquireInfo> {
        let SurfaceSwapchainContext {
            window,
            surface_loader,
            surface_khr,
            swapchain_format,
            swapchain_loader,
            swapchain,
            swapchain_images,
            swapchain_image_views,
            render_finished_semaphores
        } = self.surface_swapchain.as_ref().unwrap();

        let mut per_frame_data = self.graphics_submission_slots.take();
        let present_complete_semaphore = per_frame_data.present_complete_semaphore.unwrap();
        let timeline_semaphore = &mut per_frame_data.timeline_semaphore;
        
        let end_fence = per_frame_data.end_fence;
        
        let pre_wait_for_fence = Instant::now();
        /*
        let wait_value = timeline_semaphore.value();
        let timeline_semaphores = [**timeline_semaphore];
        let values = [wait_value];
        let wait_info = vk::SemaphoreWaitInfo::default()
            .semaphores(&timeline_semaphores)
            .values(&values);
        self.device.wait_semaphores(&wait_info, u64::MAX).unwrap();
        */

        if let Err(err) = self.device.wait_for_fences(&[end_fence], true, u64::MAX) {
            log::error!("wait on fence err: {:?}", err);
        } else {
            per_frame_data.query_pools.try_import_query_data(&self.device, self.timestamp_period);
        }

        self.recompiler.try_wait(&self.device, &mut self.graphics_pipelines, &mut self.compute_pipelines);

        let post_wait_for_fence = Instant::now();

        let pre_acquire_swapchain = Instant::now();
        let (acquired_swapchain_image_index, suboptimal) = swapchain_loader
            .acquire_next_image(
                *swapchain,
                u64::MAX,
                present_complete_semaphore,
                vk::Fence::null(),
            )
            .unwrap();
        let acquired_swapchain_image_index = acquired_swapchain_image_index as usize;
        let post_acquire_swapchain = Instant::now();

        let swapchain_image = swapchain_images[acquired_swapchain_image_index]; // then compose onto this...
        let swapchain_image_view = swapchain_image_views[acquired_swapchain_image_index];

        
        if suboptimal || *was_resized {
            log::debug!("suboptimal: {suboptimal}");
            log::debug!("was resized: {}", was_resized);
            
            // recreate_swapchain_callback();
            *was_resized = false;

            // give it back, since we won't be rendering the frame
            self.graphics_submission_slots.give_back(per_frame_data);

            return None;
        }

        self.device.reset_fences(&[end_fence]).unwrap();
        
        let render_finished_semaphore = render_finished_semaphores[acquired_swapchain_image_index];

        Some(SwapchainAcquireInfo {
            swapchain_image,
            swapchain_image_view,
            render_finished_semaphore,
            acquired_swapchain_image_index,
            per_frame_data,
            acquire_swapchain_duration: post_acquire_swapchain - pre_acquire_swapchain,
            wait_fence_duration: post_wait_for_fence - pre_wait_for_fence,
        })
    }

    // returns true if we should recreate the swapchain immediately
    pub unsafe fn present(&mut self, mut info: SwapchainPresentInfo) -> bool {
        let timeline_semaphore = &mut info.per_frame_data.timeline_semaphore; 
        let present_complete_semaphore = info.per_frame_data.present_complete_semaphore.unwrap();
        let render_finished_semaphore = info.render_finished_semaphore;

        let signal_value = timeline_semaphore.next_value();

        let timeline_semaphores = [**timeline_semaphore];
        let wait_semaphores = [present_complete_semaphore];
        let signal_semaphores = [render_finished_semaphore];

        let cmd = info.per_frame_data.cmd;
        let wait_masks = [vk::PipelineStageFlags::ALL_COMMANDS | vk::PipelineStageFlags::ALL_GRAPHICS | vk::PipelineStageFlags::COMPUTE_SHADER];


        // https://github.com/pannapudi/myndgera/blob/main/src/vulkan/swapchain.rs
        let wait_semaphore_infos = [
            vk::SemaphoreSubmitInfo::default()
                .semaphore(present_complete_semaphore)
                .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS),
            /*
            vk::SemaphoreSubmitInfo::default()
                .semaphore(**timeline_semaphore)
                .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .value(signal_value),
            */
        ];
        let signal_semaphore_infos = [
            vk::SemaphoreSubmitInfo::default()
                .semaphore(render_finished_semaphore)
                .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS),
            vk::SemaphoreSubmitInfo::default()
                .semaphore(**timeline_semaphore)
                .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .value(signal_value),
        ];

        let cmd_buffer_info = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
        let submit_info = vk::SubmitInfo2::default()
            .command_buffer_infos(&cmd_buffer_info)
            .signal_semaphore_infos(&signal_semaphore_infos)
            .wait_semaphore_infos(&wait_semaphore_infos);
        self.device
            .queue_submit2(self.queue, &[submit_info], info.per_frame_data.end_fence)
            .unwrap();

        let swapchains = [self.surface_swapchain.as_ref().unwrap().swapchain];
        let indices = [info.acquired_swapchain_image_index as u32];
        let present_info = vk::PresentInfoKHR::default()
            .swapchains(&swapchains)
            .image_indices(&indices)
            .wait_semaphores(&signal_semaphores);

        let suboptimal = self.surface_swapchain.as_ref().unwrap().swapchain_loader
            .queue_present(self.queue, &present_info)
            .unwrap();

        self.graphics_submission_slots.give_back(info.per_frame_data);
        suboptimal
    }


    // TODO: how should we represent this? We can add a type to the context which specifies whether or not it is a windowed or headless context
    // this could allow us to just have `acquire` and `present` methods that use either a FrameInFlightInFlight type or Swapchhain type
    pub unsafe fn acquire_no_swapchain(
        &mut self,
    ) -> FrameInFlightAcquireInfo {
        let mut per_frame_data = self.graphics_submission_slots.take();
        let end_fence = per_frame_data.end_fence;


        let signal_value = per_frame_data.timeline_semaphore.value();
        let semaphores = [*per_frame_data.timeline_semaphore];
        let values = [signal_value];
        let wait_info = vk::SemaphoreWaitInfo::default()
            .semaphores(&semaphores)
            .values(&values);
        self.device.wait_semaphores(&wait_info, u64::MAX).unwrap();

        let pre_wait_for_fence = Instant::now();
        if let Err(err) = self.device.wait_for_fences(&[end_fence], true, u64::MAX) {
            log::error!("wait on fence err: {:?}", err);
        } else {
            per_frame_data.query_pools.try_import_query_data(&self.device, self.timestamp_period);
        }
        let post_wait_for_fence = Instant::now();


        
        self.recompiler.try_wait(&self.device, &mut self.graphics_pipelines, &mut self.compute_pipelines);
        self.device.reset_fences(&[end_fence]).unwrap();
        
        FrameInFlightAcquireInfo {
            per_frame_data,
            wait_fence_duration: post_wait_for_fence - pre_wait_for_fence,
        }
    }
    
    pub unsafe fn present_no_swapchain(&mut self, mut info: FrameInFlightPresentInfo) {
        let timeline_semaphore = &mut info.per_frame_data.timeline_semaphore; 

        let signal_value = timeline_semaphore.next_value();

        let timeline_semaphores = [**timeline_semaphore];

        let cmd = info.per_frame_data.cmd;
        let wait_masks = [vk::PipelineStageFlags::ALL_COMMANDS | vk::PipelineStageFlags::ALL_GRAPHICS | vk::PipelineStageFlags::COMPUTE_SHADER];


        // https://github.com/pannapudi/myndgera/blob/main/src/vulkan/swapchain.rs
        let wait_semaphore_infos = [];
        let signal_semaphore_infos = [
            vk::SemaphoreSubmitInfo::default()
                .semaphore(**timeline_semaphore)
                .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .value(signal_value),
        ];

        let cmd_buffer_info = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
        let submit_info = vk::SubmitInfo2::default()
            .command_buffer_infos(&cmd_buffer_info)
            .signal_semaphore_infos(&signal_semaphore_infos)
            .wait_semaphore_infos(&wait_semaphore_infos);
        self.device
            .queue_submit2(self.queue, &[submit_info], info.per_frame_data.end_fence)
            .unwrap();

        self.graphics_submission_slots.give_back(info.per_frame_data);
    }

    pub unsafe fn acquire_present_per_frame_loop(
        &mut self, 
        callback: impl FnOnce(&mut InnerGraphicsContext, &mut FrameInFlightAcquireInfo),
    ) {
        let mut data = self.acquire_no_swapchain();
        callback(self, &mut data);
        self.present_no_swapchain(FrameInFlightPresentInfo { per_frame_data: data.per_frame_data });
    }

}

#[test]
fn create_context() {
    env_logger::builder().is_test(true).filter_level(log::LevelFilter::Trace).try_init();
    
    unsafe {
        let context = InnerGraphicsContext::new(None, ContextSettings::testing());
        context.destroy();
    }
}

#[test]
fn create_context_test_loop() {
    env_logger::builder().is_test(true).filter_level(log::LevelFilter::Trace).try_init();
    
    unsafe {
        let mut context = InnerGraphicsContext::new(None, ContextSettings::testing());
        
        context.acquire_present_per_frame_loop(|ctx, fif| {
            let cmd = fif.per_frame_data.cmd;
            
            let cmd_buffer_begin_info = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            ctx.device.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty()).unwrap();
            ctx.device.begin_command_buffer(cmd, &cmd_buffer_begin_info).unwrap();
            fif.per_frame_data.scratch_buffer.begin_of_cmd_recording(ctx.queue_family_index, &ctx.device, cmd);
            ctx.device.end_command_buffer(cmd).unwrap();
        });
        
        context.destroy();
    }
}


#[test]
fn create_context_test_loop_multiple() {
    env_logger::builder().is_test(true).filter_level(log::LevelFilter::Trace).try_init();
    
    unsafe {
        let mut context = InnerGraphicsContext::new(None, ContextSettings::testing());
        let frames_in_flight = context.graphics_submission_slots.len();
        
        for _ in 0..frames_in_flight {
            context.acquire_present_per_frame_loop(|ctx, fif| {
                let cmd = fif.per_frame_data.cmd;
                
                let cmd_buffer_begin_info = vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
                ctx.device.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty()).unwrap();
                ctx.device.begin_command_buffer(cmd, &cmd_buffer_begin_info).unwrap();
                fif.per_frame_data.scratch_buffer.begin_of_cmd_recording(ctx.queue_family_index, &ctx.device, cmd);
                ctx.device.end_command_buffer(cmd).unwrap();
            });
        }
        
        
        context.destroy();
    }
}


#[test]
fn create_context_test_task_graph() {
    env_logger::builder().is_test(true).filter_level(log::LevelFilter::Trace).try_init();
    
    unsafe {
        let mut context = InnerGraphicsContext::new(None, ContextSettings::testing());
        let frames_in_flight = context.graphics_submission_slots.len();

        let buffer = crate::buffer::create_buffer_gpu_default_flags(&context, 4, "");

        for _ in 0..frames_in_flight {
            context.acquire_present_per_frame_loop(|ctx, fif| {
                let cmd = fif.per_frame_data.cmd;

                let mut task_graph = crate::task_graph::TaskGraph::<()>::default();
                
                let resource = crate::task_graph::VirtualBuffer("buffer");
                task_graph.add(crate::task_graph::TransferTaskBuilder::clear_buffer(resource));
                task_graph.add(crate::task_graph::TransferTaskBuilder::write_buffer(resource, vec![67, 67, 42, 0]));
                task_graph.add(crate::task_graph::TransferTaskBuilder::write_buffer(resource, vec![67, 67, 42, 0]));

                let compiled = task_graph.compile();                
                
                let cmd_buffer_begin_info = vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
                ctx.device.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty()).unwrap();
                ctx.device.begin_command_buffer(cmd, &cmd_buffer_begin_info).unwrap();
                fif.per_frame_data.scratch_buffer.begin_of_cmd_recording(ctx.queue_family_index, &ctx.device, cmd);

                compiled.execute(HashMap::from_iter(std::iter::once((resource, buffer.buffer))), HashMap::new(), ctx, &mut fif.per_frame_data, &mut ());

                ctx.device.end_command_buffer(cmd).unwrap();
            });
        }

        context.device.device_wait_idle().unwrap();

        buffer.destroy(&context.device, &mut context.allocator.lock().unwrap());
                
        context.destroy();
    }
}

#[test]
fn create_context_test_sparse_buffer() {
    env_logger::builder().is_test(true).filter_level(log::LevelFilter::Trace).try_init();
    
    unsafe {
        let mut ctx = InnerGraphicsContext::new(None, ContextSettings::testing());
        let frames_in_flight = ctx.graphics_submission_slots.len();
        
        let mut sparse_buffer = crate::buffer::create_sparse_partially_resident_buffer_super(&ctx, 4294967292, "4 gigabyte buffer");
        assert_eq!(sparse_buffer.allocations.len(), 0);

        let mut sparse_buffer_2 = crate::buffer::create_sparse_partially_resident_buffer_super(&ctx, 4294967292, "4 gigabyte buffer B");
        assert_eq!(sparse_buffer_2.allocations.len(), 0);

        const KB: u64 = 1024;
        const MB: u64 = KB*1024;

        ctx.acquire_present_per_frame_loop(|ctx, fif| {
            let cmd = fif.per_frame_data.cmd;
            
            let cmd_buffer_begin_info = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            ctx.device.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty()).unwrap();
            ctx.device.begin_command_buffer(cmd, &cmd_buffer_begin_info).unwrap();
            fif.per_frame_data.scratch_buffer.begin_of_cmd_recording(ctx.queue_family_index, &ctx.device, cmd);

            let mut ts = &mut fif.per_frame_data.timeline_semaphore;

            sparse_buffer.make_sure_allocated_blocks_in_range(&mut ts, 0, 40, &mut ctx.allocator.lock().unwrap(), &ctx.device, ctx.queue, cmd);
            assert_eq!(sparse_buffer.allocations.len(), 1);

            sparse_buffer.make_sure_allocated_blocks_in_range(&mut ts, MB, 40, &mut ctx.allocator.lock().unwrap(), &ctx.device, ctx.queue, cmd);
            assert_eq!(sparse_buffer.allocations.len(), 2);
            
            sparse_buffer.make_sure_allocated_blocks_in_range(&mut ts, MB, 40, &mut ctx.allocator.lock().unwrap(), &ctx.device, ctx.queue, cmd);
            assert_eq!(sparse_buffer.allocations.len(), 2);

            sparse_buffer.make_sure_allocated_blocks_in_range(&mut ts, 0, MB, &mut ctx.allocator.lock().unwrap(), &ctx.device, ctx.queue, cmd);
            assert_eq!(sparse_buffer.allocations.len(), 1+MB.div_ceil(sparse_buffer.block_size) as usize);

            let block_size = sparse_buffer_2.block_size;
            let in_block_0_close_to_edge = block_size - 8;
            
            // this should touch block 0 AND block 1 as well
            sparse_buffer_2.make_sure_allocated_blocks_in_range(&mut ts, in_block_0_close_to_edge, 16, &mut ctx.allocator.lock().unwrap(), &ctx.device, ctx.queue, cmd);

            assert_eq!(sparse_buffer_2.allocations.len(), 2);


            ctx.device.end_command_buffer(cmd).unwrap();
        });


        ctx.device.device_wait_idle().unwrap();

        sparse_buffer.destroy(&ctx.device, &mut ctx.allocator.lock().unwrap());
                
        ctx.destroy();
    }
}


#[test]
fn create_context_test_task_graph_readback() {
    env_logger::builder().is_test(true).filter_level(log::LevelFilter::Trace).try_init();
    
    unsafe {
        let mut context = InnerGraphicsContext::new(None, ContextSettings::testing());
        let frames_in_flight = context.graphics_submission_slots.len();
        
        let readback_buffer = crate::buffer::create_buffer_with_location_with_flags_super(&context, 4, "", vk::BufferUsageFlags::empty(), gpu_allocator::MemoryLocation::GpuToCpu);

        const DATA_TO_WRITE: &'static [u8] = &[67, 67, 42, 0];

        for _ in 0..frames_in_flight {
            context.acquire_present_per_frame_loop(|ctx, fif| {
                let cmd = fif.per_frame_data.cmd;

                let mut task_graph = crate::task_graph::TaskGraph::<()>::default();
                
                let resource = crate::task_graph::VirtualBuffer("buffer");
                task_graph.add(crate::task_graph::TransferTaskBuilder::write_buffer(resource, DATA_TO_WRITE.to_vec()));

                let compiled = task_graph.compile();                
                
                let cmd_buffer_begin_info = vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
                ctx.device.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty()).unwrap();
                ctx.device.begin_command_buffer(cmd, &cmd_buffer_begin_info).unwrap();
                fif.per_frame_data.scratch_buffer.begin_of_cmd_recording(ctx.queue_family_index, &ctx.device, cmd);

                compiled.execute(HashMap::from_iter(std::iter::once((resource, readback_buffer.buffer))), HashMap::new(), ctx, &mut fif.per_frame_data, &mut ());

                ctx.device.end_command_buffer(cmd).unwrap();
            });
        }

        context.device.device_wait_idle().unwrap();

        let bytes = readback_buffer.allocation.mapped_slice().unwrap();
        assert!(bytes.len() >= 4);
        assert_eq!(&bytes[0..4], DATA_TO_WRITE);

        readback_buffer.destroy(&context.device, &mut context.allocator.lock().unwrap());
                
        context.destroy();
    }
}


#[test]
fn create_context_record_on_compute_queue() {
    env_logger::builder().is_test(true).filter_level(log::LevelFilter::Trace).try_init();
    
    unsafe {
        let mut context = InnerGraphicsContext::new(None, ContextSettings::testing());
        let frames_in_flight = context.graphics_submission_slots.len();
        
        const DATA_TO_WRITE: &'static [u8] = &[67, 67, 42, 0];

        for _ in 0..frames_in_flight {
            context.acquire_present_per_frame_loop(|ctx, fif| {
                let cmd = fif.per_frame_data.cmd;
                
                let cmd_buffer_begin_info = vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
                ctx.device.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty()).unwrap();
                ctx.device.begin_command_buffer(cmd, &cmd_buffer_begin_info).unwrap();
                fif.per_frame_data.scratch_buffer.begin_of_cmd_recording(ctx.queue_family_index, &ctx.device, cmd);

                ctx.device.end_command_buffer(cmd).unwrap();

                // this automatically starts the cmd recording
                let container = ctx.dedicated_compute_submission_slots.as_mut().unwrap();
                let compute_slot = container.acquire_start_record(&ctx.device);
                let compute_cmd = compute_slot.cmd;

                // this automatically stops the cmd buffer recording
                container.end_record_submit(compute_slot, &ctx.device);
            });
        }
        
        context.destroy();
    }
}


#[test]
fn create_context_alternative_acquire_submit_loop() {
    env_logger::builder().is_test(true).filter_level(log::LevelFilter::Trace).try_init();
    
    unsafe {
        let mut ctx = InnerGraphicsContext::new(None, ContextSettings::testing());
        let frames_in_flight = ctx.graphics_submission_slots.len();
        
        const DATA_TO_WRITE: &'static [u8] = &[67, 67, 42, 0];

        for _ in 0..frames_in_flight {
            let slot = ctx.graphics_submission_slots.acquire_start_record(&ctx.device);
            ctx.graphics_submission_slots.end_record_submit(slot, &ctx.device);
        }
        
        ctx.destroy();
    }
}