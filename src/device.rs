
use std::any::TypeId;use std::collections::HashMap;
use std::marker::PhantomData;

use lye::vk::{self, TaggedStructure};

use crate::others;
use crate::swapchain::SurfaceType;
use vk::*;


macro_rules! impl_check_niceties_and_required {
    ($i:ident, $($required:ident)*, $($niceties:ident)*) => {
        fn check_required(&self) -> bool {
            $(
                {
                    let feature_name = stringify!($required);
                    let super_feature_name = stringify!($i); // super feature, featuring the creature. larry.

                    if self.$required == 1 {
                        log::info!("required feature '{}' supported", feature_name);
                    } else {
                        log::error!("required feature '{}' of features '{}' not supported", feature_name, super_feature_name);
                        return false;
                    }
                }

            )*

            true
        }

        fn check_niceties(&self) {
            $(
                {
                    let feature_name = stringify!($niceties);
                    let super_feature_name = stringify!($i); // super feature, featuring the creature. larry.

                    if self.$niceties == 1 {
                        log::info!("nice-to-have feature '{}' supported", feature_name);
                    } else {
                        log::warn!("nice-to-have feature '{}' of features '{}' not supported", feature_name, super_feature_name);
                    }
                }

            )*
        }
    };
}



macro_rules! impl_extended_feature_inner_without_lifetime {
    ($i:ident, $($required:ident)*, $($niceties:ident)*) => {
        impl ExtendedFeature for $i {
            fn clone(&self) -> Box<dyn ExtendedFeature> {
                Box::new(
                    $i {
                        $(
                            $required: self.$required,
                        )*
                    
                        $(
                            $niceties: self.$niceties,
                        )*

                        ..Default::default()
                    }
                )
            }
            
            fn stringified_name(&self) -> &'static str {
                stringify!($i)
            }

            fn as_any(&self) -> &dyn std::any::Any {
                self
            }


            impl_check_niceties_and_required!($i, $($required)*, $($niceties)*);
        }
    };
}


macro_rules! impl_extended_feature_inner_with_lifetime {
    ($i:ident, $($required:ident)*, $($niceties:ident)*) => {
        impl ExtendedFeature for $i<'static> {
            fn clone(&self) -> Box<dyn ExtendedFeature> {
                Box::new(
                    $i::<'static> {
                        s_type: Self::STRUCTURE_TYPE,
                        p_next: ::core::ptr::null_mut(),
                        _marker: PhantomData,

                        $(
                            $required: self.$required,
                        )*
                    
                        $(
                            $niceties: self.$niceties,
                        )*

                        ..Default::default()
                    }
                )
            }

            fn stringified_name(&self) -> &'static str {
                stringify!($i)
            }

            fn as_any(&self) -> &dyn std::any::Any {
                self
            }

            impl_check_niceties_and_required!($i, $($required)*, $($niceties)*);
        }
    };
}

macro_rules! impl_extended_feature {
    ($i:ident, $($required:ident)*, $($niceties:ident)*) => {
        
        impl<'a> ExtendsFeaturesInner<'a> for $i<'static> {
            fn extend_physical_device_features_2<'pdf2i, 's: 'pdf2i>(&'s mut self, features: &mut vk::PhysicalDeviceFeatures2<'pdf2i>) where 'a: 'pdf2i {
                assert!(self.p_next.is_null());
                *features = features.push(self);
            }
        
            fn extend_device_create_info<'dcii, 's: 'dcii>(&'s mut self, device_create_info: &mut vk::DeviceCreateInfo<'dcii>) where 'a: 'dcii {
                assert!(self.p_next.is_null());
                *device_create_info = device_create_info.push(self);
            }
        }

        impl_extended_feature_inner_with_lifetime!($i, $($required)*, $($niceties)*);
    };
}

pub trait ExtendsFeaturesInner<'a> {
    fn extend_physical_device_features_2<'pdf2i, 's: 'pdf2i>(&'s mut self, features: &mut vk::PhysicalDeviceFeatures2<'pdf2i>) where 'a: 'pdf2i {}
    fn extend_device_create_info<'dcii, 's: 'dcii>(&'s mut self, device_create_info: &mut vk::DeviceCreateInfo<'dcii>) where 'a: 'dcii {}
}

impl<'a> ExtendsFeaturesInner<'a> for vk::PhysicalDeviceFeatures {
    fn extend_physical_device_features_2<'pdf2i, 's: 'pdf2i>(&'s mut self, features: &mut vk::PhysicalDeviceFeatures2<'pdf2i>) where 'a: 'pdf2i {
        features.features = *self;
    }

    fn extend_device_create_info<'dcii, 's: 'dcii>(&'s mut self, device_create_info: &mut vk::DeviceCreateInfo<'dcii>) where 'a: 'dcii {
        *device_create_info = device_create_info.enabled_features(self);
    }
}

pub trait ExtendedFeature: ExtendsFeaturesInner<'static> {
    fn clone(&self) -> Box<dyn ExtendedFeature>;
    fn stringified_name(&self) -> &'static str;
    fn as_any(&self) -> &dyn std::any::Any;
    fn check_required(&self) -> bool;
    fn check_niceties(&self);    
}

// robustness?
impl_extended_feature!(PhysicalDeviceRobustness2FeaturesEXT, robust_buffer_access2 robust_image_access2 null_descriptor,);

impl_extended_feature!(PhysicalDeviceComputeShaderDerivativesFeaturesNV, compute_derivative_group_quads compute_derivative_group_linear,);
impl_extended_feature!(PhysicalDeviceShaderClockFeaturesKHR, shader_subgroup_clock shader_device_clock,);
impl_extended_feature!(PhysicalDeviceShaderAtomicFloatFeaturesEXT, shader_shared_float32_atomics shader_shared_float32_atomic_add,);
impl_extended_feature!(PhysicalDeviceShaderImageAtomicInt64FeaturesEXT, shader_image_int64_atomics,);
impl_extended_feature!(PhysicalDeviceMeshShaderFeaturesEXT, mesh_shader task_shader,);
impl_extended_feature!(PhysicalDeviceExtendedDynamicState3FeaturesEXT, extended_dynamic_state3_polygon_mode,);
impl_extended_feature!(PhysicalDeviceAccelerationStructureFeaturesKHR, acceleration_structure descriptor_binding_acceleration_structure_update_after_bind,);
impl_extended_feature!(PhysicalDeviceRayQueryFeaturesKHR, ray_query,);
impl_extended_feature!(PhysicalDeviceRayTracingPositionFetchFeaturesKHR, ray_tracing_position_fetch,);
impl_extended_feature!(PhysicalDeviceVulkan11Features, storage_buffer16_bit_access uniform_and_storage_buffer16_bit_access shader_draw_parameters,);
impl_extended_feature!(PhysicalDeviceVulkan12Features, scalar_block_layout vulkan_memory_model vulkan_memory_model_device_scope storage_buffer8_bit_access uniform_and_storage_buffer8_bit_access shader_float16 shader_int8 host_query_reset timeline_semaphore shader_sampled_image_array_non_uniform_indexing shader_storage_image_array_non_uniform_indexing shader_storage_buffer_array_non_uniform_indexing shader_storage_texel_buffer_array_non_uniform_indexing buffer_device_address buffer_device_address_capture_replay descriptor_indexing descriptor_binding_partially_bound descriptor_binding_sampled_image_update_after_bind descriptor_binding_storage_buffer_update_after_bind descriptor_binding_storage_image_update_after_bind descriptor_binding_uniform_buffer_update_after_bind descriptor_binding_variable_descriptor_count runtime_descriptor_array,);
impl_extended_feature!(PhysicalDeviceVulkan13Features, synchronization2 maintenance4 dynamic_rendering robust_image_access,);
impl_extended_feature!(PhysicalDeviceVulkan14Features, host_image_copy,);

impl_extended_feature_inner_without_lifetime!(PhysicalDeviceFeatures,
    shader_int16
    shader_int64
    multi_draw_indirect
    sparse_residency_image3_d
    sparse_binding
    sparse_residency_buffer
    
    fill_mode_non_solid
    
    pipeline_statistics_query
    sampler_anisotropy
    robust_buffer_access
    shader_float64
,);

pub struct Intermediates {
    pub base_features: PhysicalDeviceFeatures,
    pub features: HashMap<TypeId, Box<dyn ExtendedFeature>>,
}

impl Intermediates {
    pub fn new() -> Self {
        Self {
            base_features: Default::default(),
            features: Default::default(),
        }
    }

    pub fn insert_default<T: ExtendedFeature + Default + 'static>(&mut self) {
        self.features.insert(TypeId::of::<T>(), Box::new(T::default()));
    }

    pub fn insert<T: ExtendedFeature + 'static>(&mut self, value: T) {
        self.features.insert(TypeId::of::<T>(), Box::new(value));
    }

    pub fn get<T: ExtendedFeature + 'static>(&self) -> Option<&T> {
        self.features.get(&TypeId::of::<T>()).map(|boxed| boxed.as_any().downcast_ref::<T>().unwrap())
    }
    
    fn check_required(&self) -> Option<()> {
        for (_, feature) in self.features.iter() {
            if !feature.check_required() {
                return None;
            }

            feature.check_niceties();
        }

        Some(())
    }
}

pub unsafe fn get_physical_device_features_and_check(instance: &lye::Instance, physical_device: vk::PhysicalDevice) -> Option<Intermediates> {
    let mut physical_device_features = vk::PhysicalDeviceFeatures2::default();
    
    let mut intermediates = Intermediates::new();
    
    intermediates.insert_default::<vk::PhysicalDeviceComputeShaderDerivativesFeaturesNV>();
    intermediates.insert_default::<vk::PhysicalDeviceShaderClockFeaturesKHR>();
    intermediates.insert_default::<vk::PhysicalDeviceShaderAtomicFloatFeaturesEXT>();
    intermediates.insert_default::<vk::PhysicalDeviceShaderImageAtomicInt64FeaturesEXT>();
    intermediates.insert_default::<vk::PhysicalDeviceMeshShaderFeaturesEXT>();
    intermediates.insert_default::<vk::PhysicalDeviceExtendedDynamicState3FeaturesEXT>();
    intermediates.insert_default::<vk::PhysicalDeviceAccelerationStructureFeaturesKHR>();
    intermediates.insert_default::<vk::PhysicalDeviceRayQueryFeaturesKHR>();
    intermediates.insert_default::<vk::PhysicalDeviceRayTracingPositionFetchFeaturesKHR>();
    intermediates.insert_default::<vk::PhysicalDeviceVulkan11Features>();
    intermediates.insert_default::<vk::PhysicalDeviceVulkan12Features>();
    intermediates.insert_default::<vk::PhysicalDeviceVulkan13Features>();
    intermediates.insert_default::<vk::PhysicalDeviceVulkan14Features>();
    intermediates.insert_default::<vk::PhysicalDeviceRobustness2FeaturesEXT>();

    for (_, feature) in intermediates.features.iter_mut() {
        feature.extend_physical_device_features_2(&mut physical_device_features);
    }

    instance.get_physical_device_features2(physical_device, &mut physical_device_features);

    let base_features = physical_device_features.features;
    let physical_device_base_features_supported = base_features.check_required();

    // we are running on a modern version of vulkan, these should be enabled by default by now...
    assert!(physical_device_base_features_supported);
    intermediates.base_features = base_features;
    intermediates.check_required()?;
    Some(intermediates)
}

pub struct QueueFamilyAndQueue {
    pub family: u32,
    pub queue: vk::Queue,
}

pub struct DeviceQueues {
    pub main: QueueFamilyAndQueue,
    pub compute: Option<QueueFamilyAndQueue>,
    pub transfer: Option<QueueFamilyAndQueue>,
}

pub unsafe fn create_device_and_queues(
    instance: &lye::Instance,
    physical_device: vk::PhysicalDevice,
    surface_data: &Option<SurfaceType>,
    intermediates: Intermediates,
) -> (lye::Device, DeviceQueues) {
    let queue_family_properties =
        instance.get_physical_device_queue_family_properties(physical_device);
    let main_queue_family_index = others::find_graphics_queue_family_index(
        physical_device,
        &queue_family_properties,
        surface_data,
    ).expect("main graphics queue family not found");

    let opt_compute_queue_family_index = others::find_compute_queue_family_index(physical_device, &queue_family_properties);
    let opt_transfer_queue_family_index = others::find_transfer_queue_family_index(physical_device, &queue_family_properties);

    let default_queue_priorities = vec![1.0f32];
    let lowest_queue_priorities = vec![0.1f32];
    
    let mut device_queue_create_infos = vec![
        vk::DeviceQueueCreateInfo::default()
            .queue_priorities(&default_queue_priorities)
            .queue_family_index(main_queue_family_index)
    ];

    if let Some(compute_queue_family_index) = opt_compute_queue_family_index {
        device_queue_create_infos.push(
            vk::DeviceQueueCreateInfo::default()
                .queue_priorities(&lowest_queue_priorities)
                .queue_family_index(compute_queue_family_index)
        );
    }
    
    // TODO: if the async transfer queue family index is itself shared with the async compute queue, should we still create a new queue for that?
    // we can have an async compute queue and async transfer queue, but they can be from the same family. is that ok?

    if let Some(transfer_queue_family_index) = opt_transfer_queue_family_index {
        device_queue_create_infos.push(
            vk::DeviceQueueCreateInfo::default()
                .queue_priorities(&default_queue_priorities)
                .queue_family_index(transfer_queue_family_index)
        );
    }

    let device_features_base = intermediates.base_features;

    let mut device_extension_names = vec![        
        // host / device
        lye::ext::host_query_reset::NAME,
        lye::ext::host_image_copy::NAME,
        lye::khr::buffer_device_address::NAME,
        lye::khr::timeline_semaphore::NAME,
        lye::khr::deferred_host_operations::NAME,

        // extra shader / pipeline extensions
        lye::khr::dynamic_rendering::NAME,
        lye::ext::mesh_shader::NAME,
        lye::khr::shader_float16_int8::NAME,
        lye::khr::shader_atomic_int64::NAME,
        lye::khr::shader_clock::NAME,
        lye::ext::shader_image_atomic_int64::NAME,
        lye::ext::shader_atomic_float::NAME,
        lye::khr::shader_draw_parameters::NAME,
        lye::ext::extended_dynamic_state3::NAME,
        lye::khr::compute_shader_derivatives::NAME,

        // ray tracing extensions
        lye::khr::ray_tracing_position_fetch::NAME,
        lye::khr::acceleration_structure::NAME,
        lye::khr::ray_query::NAME,
    ];

    if surface_data.is_some() { 
        device_extension_names.push(lye::khr::swapchain::NAME);
    }

    let device_extension_names_ptrs = device_extension_names
        .iter()
        .map(|cstr| cstr.as_ptr())
        .collect::<Vec<_>>();

    let mut device_create_info = vk::DeviceCreateInfo::default()
        .enabled_extension_names(&device_extension_names_ptrs)
        .enabled_features(&device_features_base)
        .queue_create_infos(&device_queue_create_infos);


    // NOTE: we HAVE to do this clone over here
    // something something "p_next pointer of each given extension must be null" and our clone function just copies it but makes sure the ptr is set to null
    // the clone function also only keeps the enabled fields of `required` and `niceties`, so the we will not try to enable features that we don't want or require 
    let mut cloned = intermediates.features.into_iter().map(|(_, x)| x.clone()).collect::<Vec<_>>();
    for feature in cloned.iter_mut() {
        feature.extend_device_create_info(&mut device_create_info);
    }

    let device = instance
        .create_device(physical_device, &device_create_info, None)
        .unwrap();
    log::info!("created device");

    let queue = device.get_device_queue(main_queue_family_index, 0);
    log::info!("fetched main graphics queue");

    let compute = opt_compute_queue_family_index.map(|family| {
        let queue = device.get_device_queue(family, 0);
        QueueFamilyAndQueue {
            family,
            queue,
        }
    });

    let transfer = opt_transfer_queue_family_index.map(|family| {
        let queue = device.get_device_queue(family, 0);
        QueueFamilyAndQueue {
            family,
            queue,
        }
    });

    log::info!("has dedicated async-compute queue: {}", compute.is_some());
    log::info!("has dedicated async-transfer queue: {}", transfer.is_some());
    

    (device, DeviceQueues {
        main: QueueFamilyAndQueue {
            family: main_queue_family_index,
            queue,
        },
        compute,
        transfer,
    })
}
