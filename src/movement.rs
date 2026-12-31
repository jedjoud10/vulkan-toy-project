pub trait Movement {
    fn new(physics_world: &mut rapier3d::prelude::PhysicsWorld) -> Self where Self: Sized;
    fn update_input(&mut self, input: &crate::input::Input, delta: f32);
    fn update_last_state(&mut self) {}
    fn update_physics(&mut self, physics_world: &mut rapier3d::prelude::PhysicsWorld, physics_delta: f32);
    fn update_frame(&mut self, interp: f32, delta: f32) {}
    fn get_camera_position(&self) -> vek::Vec3::<f32>;
    fn get_terrain_generator_target_position(&self) -> vek::Vec3::<f32>; 
    fn get_camera_rotation(&self) -> vek::Quaternion::<f32>;
}

impl Movement for crate::flycam::Flycam {
    fn new(physics_world: &mut rapier3d::prelude::PhysicsWorld) -> Self where Self: Sized {
        Self::new()
    }

    fn update_input(&mut self, input: &crate::input::Input, delta: f32) {
        self.update(input, delta);
    }

    fn update_physics(&mut self, physics_world: &mut rapier3d::prelude::PhysicsWorld, physics_delta: f32) {
    }
    
    fn get_camera_position(&self) -> vek::Vec3::<f32> {
        self.position
    }
        
    fn get_terrain_generator_target_position(&self) -> vek::Vec3::<f32> {
        self.position
    }
    
    fn get_camera_rotation(&self) -> vek::Quaternion::<f32> {
        self.rotation
    }
}

impl Movement for crate::vehicle::Vehicle {
    fn new(physics_world: &mut rapier3d::prelude::PhysicsWorld) -> Self where Self: Sized {
        crate::vehicle::Vehicle::new(physics_world)
    }

    fn update_input(&mut self, input: &crate::input::Input, delta: f32) {
        self.update_input(input);
    }

    fn update_last_state(&mut self) {
        self.last_state = self.current_state.clone();
    }

    fn update_frame(&mut self, interp: f32, delta: f32) {
        self.update_frame(interp, delta);
    }

    fn update_physics(&mut self, physics_world: &mut rapier3d::prelude::PhysicsWorld, physics_delta: f32) {
        self.update_physics(physics_world, physics_delta);
    }
    
    fn get_camera_position(&self) -> vek::Vec3::<f32> {
        self.camera_position
    }
        
    fn get_terrain_generator_target_position(&self) -> vek::Vec3::<f32> {
        self.interpolated_state.position
    }
    
    fn get_camera_rotation(&self) -> vek::Quaternion::<f32> {
        self.head_rotation_global
    }
}

impl Movement for crate::player::Player {
    fn new(physics_world: &mut rapier3d::prelude::PhysicsWorld) -> Self where Self: Sized {
        crate::player::Player::new(physics_world)
    }

    fn update_input(&mut self, input: &crate::input::Input, delta: f32) {
        self.update_input(input);
    }

    fn update_last_state(&mut self) {
        self.last_state = self.current_state.clone();
    }

    fn update_frame(&mut self, interp: f32, delta: f32) {
        self.update_frame(interp, delta);
    }

    fn update_physics(&mut self, physics_world: &mut rapier3d::prelude::PhysicsWorld, physics_delta: f32) {
        self.update_physics(physics_world, physics_delta);
    }
    
    fn get_camera_position(&self) -> vek::Vec3::<f32> {
        self.camera_position
    }
        
    fn get_terrain_generator_target_position(&self) -> vek::Vec3::<f32> {
        self.interpolated_state.position
    }
    
    fn get_camera_rotation(&self) -> vek::Quaternion::<f32> {
        self.head_rotation_global
    }
}