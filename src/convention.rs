//! Blender-space conventions at the tool boundary.
//!
//! Blender is Z-up, right-handed, measured in metres and radians, with XYZ
//! Euler angles. The three-d renderer is Y-up. The conversion is a fixed basis
//! change `C`:
//!
//! ```text
//! render.x =  bpy.x
//! render.y =  bpy.z
//! render.z = -bpy.y
//! ```
//!
//! Vectors, positions and scale use `C`; rotations use `C R C^T` so a rotation
//! about Blender's Z axis becomes a rotation about the renderer's Y axis.

use glam::{EulerRot, Mat3, Quat, Vec3};

/// Blender Z-up position/vector -> renderer Y-up.
pub fn bpy_to_render(v: [f32; 3]) -> [f32; 3] {
    [v[0], v[2], -v[1]]
}

/// Renderer Y-up position/vector -> Blender Z-up.
pub fn render_to_bpy(v: [f32; 3]) -> [f32; 3] {
    [v[0], -v[2], v[1]]
}

/// Blender dimensions (X, Y, Z) -> renderer dimensions (X, Y, Z).
pub fn bpy_dimensions_to_render(v: [f32; 3]) -> [f32; 3] {
    [v[0], v[2], v[1]]
}

pub fn render_dimensions_to_bpy(v: [f32; 3]) -> [f32; 3] {
    [v[0], v[2], v[1]]
}

/// Blender scale -> renderer scale. Scale is axis-aligned, so it follows the
/// same permutation as dimensions.
pub fn bpy_scale_to_render(v: [f32; 3]) -> [f32; 3] {
    [v[0], v[2], v[1]]
}

pub fn render_scale_to_bpy(v: [f32; 3]) -> [f32; 3] {
    [v[0], v[2], v[1]]
}

fn basis() -> Mat3 {
    Mat3::from_cols(
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(0.0, 0.0, -1.0),
        Vec3::new(0.0, 1.0, 0.0),
    )
}

/// Rotate a Blender rotation into renderer space.
pub fn rotation_bpy_to_render(rotation: Mat3) -> Mat3 {
    let c = basis();
    c * rotation * c.transpose()
}

pub fn rotation_render_to_bpy(rotation: Mat3) -> Mat3 {
    let c = basis();
    c.transpose() * rotation * c
}

/// Blender XYZ Euler radians -> renderer XYZ Euler radians.
pub fn bpy_euler_to_render(euler: [f32; 3]) -> [f32; 3] {
    let q = Quat::from_euler(EulerRot::XYZ, euler[0], euler[1], euler[2]);
    let rotated = Quat::from_mat3(&rotation_bpy_to_render(Mat3::from_quat(q)));
    let (x, y, z) = rotated.to_euler(EulerRot::XYZ);
    [x, y, z]
}

/// Renderer XYZ Euler radians -> Blender XYZ Euler radians.
pub fn render_euler_to_bpy(euler: [f32; 3]) -> [f32; 3] {
    let q = Quat::from_euler(EulerRot::XYZ, euler[0], euler[1], euler[2]);
    let rotated = Quat::from_mat3(&rotation_render_to_bpy(Mat3::from_quat(q)));
    let (x, y, z) = rotated.to_euler(EulerRot::XYZ);
    [x, y, z]
}

/// Blender quaternion `[x, y, z, w]` -> renderer `[x, y, z, w]`.
pub fn bpy_quat_to_render(q: [f32; 4]) -> [f32; 4] {
    let quat = Quat::from_xyzw(q[0], q[1], q[2], q[3]).normalize();
    Quat::from_mat3(&rotation_bpy_to_render(Mat3::from_quat(quat))).to_array()
}

/// Renderer quaternion `[x, y, z, w]` -> Blender `[x, y, z, w]`.
pub fn render_quat_to_bpy(q: [f32; 4]) -> [f32; 4] {
    let quat = Quat::from_xyzw(q[0], q[1], q[2], q[3]).normalize();
    Quat::from_mat3(&rotation_render_to_bpy(Mat3::from_quat(quat))).to_array()
}

/// Numpad view names mapped to renderer orbit angles `(yaw, pitch)`.
///
/// Blender: front looks along +Y, right along -X, top down -Z. The renderer
/// camera orbits on +Y, so Blender's front becomes yaw +90 degrees.
pub fn view_angles(view: &str) -> Option<(f32, f32)> {
    let half_pi = std::f32::consts::FRAC_PI_2;
    match view.trim().to_ascii_lowercase().as_str() {
        "front" | "numpad1" | "numpad_1" => Some((half_pi, 0.0)),
        "back" | "ctrl_numpad1" | "numpad1_back" => Some((-half_pi, 0.0)),
        "right" | "numpad3" | "numpad_3" => Some((0.0, 0.0)),
        "left" | "ctrl_numpad3" | "numpad3_left" => Some((std::f32::consts::PI, 0.0)),
        "top" | "numpad7" | "numpad_7" => Some((0.0, 1.5)),
        "bottom" | "ctrl_numpad7" | "numpad7_bottom" => Some((0.0, -1.5)),
        "three_quarter" | "user" | "persp" | "current" => Some((-0.9, 0.35)),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f32, b: f32) -> bool {
        (a - b).abs() < 1e-5
    }

    #[test]
    fn position_roundtrip_preserves_blender_space() {
        let p = [1.5, -2.0, 3.25];
        let back = render_to_bpy(bpy_to_render(p));
        for axis in 0..3 {
            assert!(close(back[axis], p[axis]), "axis {axis}: {back:?}");
        }
    }

    #[test]
    fn blender_z_up_becomes_renderer_y_up() {
        assert_eq!(bpy_to_render([0.0, 0.0, 2.0]), [0.0, 2.0, 0.0]);
        assert_eq!(bpy_to_render([0.0, 3.0, 0.0]), [0.0, 0.0, -3.0]);
    }

    #[test]
    fn rotation_roundtrip_preserves_euler() {
        let euler = [0.3, -0.4, 0.5];
        let back = render_euler_to_bpy(bpy_euler_to_render(euler));
        for axis in 0..3 {
            assert!(close(back[axis], euler[axis]), "axis {axis}: {back:?}");
        }
    }

    #[test]
    fn blender_z_rotation_becomes_renderer_y_rotation() {
        // Rotating 90 degrees about Blender +Z maps +X to +Y in Blender, which
        // is renderer -Z (bpy +Y -> render -Z).
        let q = bpy_quat_to_render(Quat::from_rotation_z(std::f32::consts::FRAC_PI_2).to_array());
        let v = Quat::from_array(q) * Vec3::new(1.0, 0.0, 0.0);
        assert!(v.distance(Vec3::new(0.0, 0.0, -1.0)) < 1e-5, "{v:?}");
    }

    #[test]
    fn numpad_views_are_known() {
        assert!(view_angles("numpad1").is_some());
        assert!(view_angles("front").is_some());
        assert!(view_angles("sideways").is_none());
    }
}
