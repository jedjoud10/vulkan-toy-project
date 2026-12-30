use std::collections::HashMap;

use lye::vk;

const MAX_QUERIES: u32 = 100;

pub unsafe fn create_pipeline_stats_pool(
    device: &lye::Device
) -> vk::QueryPool {
    let create_info = vk::QueryPoolCreateInfo::default()
        .query_type(vk::QueryType::PIPELINE_STATISTICS)
        .pipeline_statistics(vk::QueryPipelineStatisticFlags::FRAGMENT_SHADER_INVOCATIONS)
        .query_count(MAX_QUERIES);
    let query = device.create_query_pool(&create_info, None).unwrap();
    device.reset_query_pool(query, 0, MAX_QUERIES);

    query
}

pub unsafe fn create_query_pool(
    device: &lye::Device
) -> vk::QueryPool {
    let create_info = vk::QueryPoolCreateInfo::default()
        .query_type(vk::QueryType::TIMESTAMP)
        .query_count(MAX_QUERIES);
    let query = device.create_query_pool(&create_info, None).unwrap();
    device.reset_query_pool(query, 0, MAX_QUERIES);
    query
}

pub const BUFFER_SIZE: usize = 32;

#[derive(Default, Clone)]
pub struct Region {
    pub start_query_index: u32,
    pub buffer: [f64; BUFFER_SIZE]
}

impl Region {
    pub fn push(&mut self, delta_in_ms: f64) {
        self.buffer.rotate_right(1);
        self.buffer[0] = delta_in_ms;
    }

    pub fn get_average_in_ms(&self) -> f64 {
        self.buffer.iter().sum::<f64>() / BUFFER_SIZE as f64
    }
}

#[derive(Default)]
pub struct Regions {
    pub regions: HashMap<String, Region>,
    pub query_pool_count: usize,
} 

pub struct GpuQueryPools {
    pub query_pool: vk::QueryPool,
    pub pipeline_statistics_query_pool: vk::QueryPool,
    pub queries_data: Option<Regions>,
}

impl GpuQueryPools {
    pub unsafe fn new(device: &lye::Device) -> Self {
        Self {
            query_pool: create_query_pool(device),
            pipeline_statistics_query_pool: create_pipeline_stats_pool(device),
            queries_data: None,
        }
    }

    
    pub unsafe fn try_import_query_data(&mut self, device: &lye::Device, timestamp_period: f32) {
        if let Some(data) = self.queries_data.as_mut() {
            let mut timestamps = vec![0u64; data.query_pool_count];
            let okay = device.get_query_pool_results(self.query_pool, 0, &mut timestamps, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT).is_ok();
    
            if okay {
                let regions = &mut data.regions;

                for (_, region) in regions.iter_mut() {
                    let start_timestamp_value = timestamps[region.start_query_index as usize];
                    let end_timestamp_value = timestamps[region.start_query_index as usize+1];                
    
                    let delta_in_ms = ((end_timestamp_value.saturating_sub(start_timestamp_value)) as f64 * timestamp_period as f64) / 1000000.0f64;
                    region.push(delta_in_ms);
                }
            }
        }
    }

    pub unsafe fn reset(&self, device: &lye::Device, cmd: vk::CommandBuffer) {
        device.cmd_reset_query_pool(cmd, self.query_pool, 0, MAX_QUERIES);
        device.cmd_reset_query_pool(cmd, self.pipeline_statistics_query_pool, 0, MAX_QUERIES);
    }

    
    pub unsafe fn destroy(self, device: &lye::Device) {
        device.destroy_query_pool(self.query_pool, None);
        device.destroy_query_pool(self.pipeline_statistics_query_pool, None);
    }
}
