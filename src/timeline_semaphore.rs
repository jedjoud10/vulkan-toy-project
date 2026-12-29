use lye::{TaggedStructure, vk};


// https://github.com/pannapudi/myndgera/blob/main/src/vulkan/mod.rs
pub struct TimelineSemaphore {
    inner: vk::Semaphore,
    value: u64,
}

impl TimelineSemaphore {
    pub unsafe fn new(device: &lye::Device, initial_value: Option<u64>) -> Self {
        let mut create_info = vk::SemaphoreTypeCreateInfo::default()
            .semaphore_type(vk::SemaphoreType::TIMELINE)
            .initial_value(initial_value.unwrap_or_default());
        
        let create_info_super = vk::SemaphoreCreateInfo::default()
            .push(&mut create_info);

        let inner = device
            .create_semaphore(&create_info_super, None)
            .unwrap();

        Self {
            inner,
            value: initial_value.unwrap_or_default(),
        }
    }

    pub fn advance(&mut self, to: u64) -> (u64, u64) {
        let wait_value = self.value;
        self.value += to;
        let signal_value = wait_value + to;
        (wait_value, signal_value)
    }

    pub fn next_value(&mut self) -> u64 {
        self.advance(1).1
    }

    pub fn value(&self) -> u64 {
        self.value
    }
    
    pub unsafe fn destroy(&self, device: &lye::Device) {
        device.destroy_semaphore(self.inner, None);
    }
}

impl std::ops::Deref for TimelineSemaphore {
    type Target = vk::Semaphore;
    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}