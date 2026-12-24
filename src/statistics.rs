use std::collections::HashMap;
use std::time::{Duration, Instant};
use std::fmt::Write;
use lye::vk;

pub const BUFFER_SIZE: usize = 32;

struct Statistic {
    buffer: [f32; BUFFER_SIZE],
}

impl Statistic {
    pub fn new(name: &'static str) -> Self {
        Self {
            buffer: [0f32; BUFFER_SIZE],
        }
    }

    pub fn push(&mut self, value: f32) {
        self.buffer.rotate_right(1);
        self.buffer[0] = value;
    }

    pub fn get_value(&self) -> f32 {
        self.buffer.iter().sum::<f32>() / BUFFER_SIZE as f32
    }

    /*
    pub fn add_to_debug_text(&self, debug_text: &mut crate::debug_text::DebugText) {
        let unit = match self.unit {
            StatUnit::Microsecond => "us",
        };

        writeln!(debug_text, "stat \" {} \": {:.2}{}", self.name, self.get_value(), unit).unwrap();
    }
    */
}

pub struct StatisticsTracker {
    hashmap: HashMap<&'static str, Statistic>
}

impl StatisticsTracker {
    pub fn new() -> Self {
        Self {
            hashmap: Default::default(),
        }
    }

    pub fn record(&mut self, tag: &'static str, value: f32) -> f32 {
        let entry = self.hashmap.entry(tag).or_insert_with(|| {
            Statistic::new(tag)
        });

        entry.push(value);
        entry.get_value()
    }

    /*
    pub fn add_to_debug_text(&self, debug_text: &mut crate::debug_text::DebugText) {
        for (name, stat) in self.hashmap.iter() {
            stat.add_to_debug_text(debug_text);
        }
    }
    */
}