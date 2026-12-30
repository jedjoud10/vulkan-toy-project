use crate::input::{Axis, Input, MouseAxis};
use serde::{Deserialize, Serialize};
use smallvec::SmallVec;
use vek::Clamp;
use winit::keyboard::KeyCode;
use rapier3d::{control::{CharacterLength, DynamicRayCastVehicleController, KinematicCharacterController, WheelTuning}, prelude::*};

pub fn default_fov() -> f32 {
    110f32
}

pub fn horizontal_to_vertical(hfov: f32, ratio: f32) -> f32 {
    2.0 * ((hfov.to_radians() / 2.0).tan() * (1.0 / (ratio))).atan()
}


#[derive(Default)]
pub struct Camera {
    pub position: vek::Vec3<f32>,
    pub rotation: vek::Quaternion<f32>,
    pub proj_matrix: vek::Mat4<f32>,
    pub view_matrix: vek::Mat4<f32>,
    pub camera_frustum_planes: [vek::Vec4<f32>; 6],
    pub update_frustum: bool,
    pub fov: f32,
}

impl Camera {
    pub fn new() -> Self {
        Self {
            fov: default_fov(),
            ..Default::default()
        }
    }

    pub fn update_camera(&mut self, ratio: f32) {
        // recalculate projection matrices
        self.proj_matrix = vek::Mat4::<f32>::perspective_rh_no(horizontal_to_vertical(self.fov.clamp(0.0001f32, 180f32), ratio), ratio, 0.1f32, 10000.0f32);
        self.view_matrix = vek::Mat4::look_at_rh(self.position, self.forward() + self.position, self.up());

        // https://github.com/jedjoud10/cflake-engine/blob/3369199f0cfa8b220edc0363a76401b50c83fada/crates/math/src/bounds/frustum.rs#L47
        if self.update_frustum {
            let columns = (self.proj_matrix * self.view_matrix).transposed().into_col_arrays();
            let columns = columns
                .into_iter()
                .map(vek::Vec4::from)
                .collect::<SmallVec<[vek::Vec4<f32>; 4]>>();

            // Magic from https://www.braynzarsoft.net/viewtutorial/q16390-34-aabb-cpu-side-frustum-culling
            // And also from https://gamedev.stackexchange.com/questions/156743/finding-the-normals-of-the-planes-of-a-view-frustum
            // YAY https://stackoverflow.com/questions/12836967/extracting-view-frustum-planes-gribb-hartmann-method
            let left = columns[3] + columns[0];
            let right = columns[3] - columns[0];
            let top = columns[3] - columns[1];
            let bottom = columns[3] + columns[1];
            let near = columns[3] + columns[2];
            let far = columns[3] - columns[2];
            
            self.camera_frustum_planes = [top, bottom, left, right, near, far].map(|x| {
                let magnitude = x.xyz().magnitude();
                let normal = x.xyz().normalized();
                let distance = x.w / magnitude;

                normal.with_w(distance)
            })
        }
    }
    
    pub fn forward(&self) -> vek::Vec3<f32> {
        vek::Mat4::from(self.rotation).mul_direction(-vek::Vec3::unit_z())
    }

    pub fn up(&self) -> vek::Vec3<f32> {
        vek::Mat4::from(self.rotation).mul_direction(vek::Vec3::unit_y())
    }
}
