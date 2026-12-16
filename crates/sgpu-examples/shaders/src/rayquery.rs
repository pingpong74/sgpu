use sgpu_shaders::{
    BufferId, Read, ReadOnlyBuffer, StorageImageId, TlasId, Write, get_rw_2d_f,
    ray_query::{ray_any, ray_closest, ray_visibility},
};
use spirv_std::{ray_tracing::RayFlags, spirv};

use glam::{UVec2, UVec3, Vec2, Vec3, Vec4};

const FACE_NORMALS: [Vec3; 6] = [
    Vec3::new(1.0, 0.0, 0.0),
    Vec3::new(-1.0, 0.0, 0.0),
    Vec3::new(0.0, 1.0, 0.0),
    Vec3::new(0.0, -1.0, 0.0),
    Vec3::new(0.0, 0.0, 1.0),
    Vec3::new(0.0, 0.0, -1.0),
];

const PALETTE: [Vec3; 5] = [
    Vec3::new(0.85, 0.35, 0.3),
    Vec3::new(0.95, 0.75, 0.25),
    Vec3::new(0.35, 0.75, 0.45),
    Vec3::new(0.3, 0.55, 0.85),
    Vec3::new(0.7, 0.4, 0.8),
];

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PushConstants {
    pub output: StorageImageId<Write>,
    pub tlas: TlasId,
    pub instances: BufferId<Read>,
    pub width: u32,
    pub height: u32,
    pub origin: [f32; 3],
    /// Unit vector the camera looks along
    pub forward: [f32; 3],
    /// `tan(fov / 2)` of the camera
    pub fov_scale: f32,
}

/// One ray per pixel: `ray_closest` shades the hit, `ray_visibility` shadows
/// it and `ray_any` outlines the silhouette against the sky.
#[spirv(compute(threads(8, 8, 1)))]
pub fn rayquery_cs(#[spirv(global_invocation_id)] id: UVec3, #[spirv(push_constant)] push: &PushConstants) {
    if id.x >= push.width || id.y >= push.height {
        return;
    }

    let forward = Vec3::from_array(push.forward).normalize();
    let right = Vec3::Y.cross(forward).normalize();
    let up = forward.cross(right);
    let aspect = push.width as f32 / push.height as f32;
    let origin = Vec3::from_array(push.origin);

    let pixel = Vec2::new(id.x as f32, id.y as f32);
    let size = Vec2::new(push.width as f32, push.height as f32);

    let direction = |offset: Vec2| {
        let ndc = (pixel + offset + Vec2::splat(0.5)) / size * 2.0 - Vec2::ONE;
        (forward + right * (ndc.x * aspect * push.fov_scale) - up * (ndc.y * push.fov_scale)).normalize()
    };

    let tlas = push.tlas.get_tlas();

    // The primary ray leaves opaqueness to the geometry flags: an opaque
    // build is committed by the fixed function and never suspends `proceed`,
    // a non-opaque one suspends on every triangle and `ray_closest` confirms
    // it itself. The outline and shadow rays force opaque hits instead
    // (`RayFlags::OPAQUE`), which are committed without ever asking the
    // shader — both halves of the `proceed` contract get exercised.
    let hit = ray_closest(&tlas, RayFlags::NONE, 0xff, origin, 0.0, direction(Vec2::ZERO), 100.0);

    let color = match hit {
        // Sky. A pixel that misses but whose neighbours hit gets an outline,
        // so the silhouette is still visible against the background.
        None => {
            const NEIGHBOURS: [Vec2; 4] = [
                Vec2::new(-1.0, 0.0),
                Vec2::new(1.0, 0.0),
                Vec2::new(0.0, -1.0),
                Vec2::new(0.0, 1.0),
            ];

            // Indexed loop: `for x in [..; 4]` lowers into core's slice
            // iterator, whose array-to-slice unsize coercion rustc_codegen_spirv
            // cannot represent.
            let mut outline = false;
            let mut i = 0;
            while i < NEIGHBOURS.len() {
                let neighbour = ray_any(&tlas, RayFlags::OPAQUE | RayFlags::TERMINATE_ON_FIRST_HIT, 0xff, origin, 0.0, direction(NEIGHBOURS[i]), 100.0);
                if neighbour.is_some() {
                    outline = true;
                    break;
                }
                i += 1;
            }
            if outline {
                Vec3::new(0.92, 0.94, 1.0)
            } else {
                let t = (direction(Vec2::ZERO).y * 0.5 + 0.5).clamp(0.0, 1.0);
                Vec3::new(0.55, 0.7, 0.95).lerp(Vec3::new(0.06, 0.1, 0.24), t)
            }
        }
        Some(closest) => {
            let ray_dir = direction(Vec2::ZERO);
            let point = origin + ray_dir * closest.t;

            // Every instance is the same cube, axis aligned in object space,
            // so the hit face's outward normal is its primitive's own face
            // normal. Take it through the hit instance's transform — read
            // straight out of the record the build read — back to world space.
            let records = ReadOnlyBuffer::<f32>::get(push.instances);
            let base = closest.instance_custom_index * 64;
            let at = |offset: u32| records.load(base + offset);
            let n = FACE_NORMALS[(closest.primitive_index / 2) as usize];
            let outward = Vec3::new(at(0) * n.x + at(4) * n.y + at(8) * n.z, at(16) * n.x + at(20) * n.y + at(24) * n.z, at(32) * n.x + at(36) * n.y + at(40) * n.z).normalize();
            // The floor slab is scaled, never rotated, so its axis normals
            // stay axis aligned after the transform.
            let normal = if outward.dot(ray_dir) < 0.0 {
                outward
            } else {
                -outward
            };

            let albedo = if closest.instance_custom_index == 0 {
                // Instance 0 is the floor slab
                Vec3::new(0.62, 0.6, 0.58)
            } else {
                PALETTE[((closest.instance_custom_index - 1) as usize) % PALETTE.len()]
            };
            let albedo = albedo * (0.8 + 0.2 * closest.barycentrics.x);

            let light = Vec3::new(0.7, 0.6, 0.15).normalize();
            let lit = ray_visibility(&tlas, RayFlags::OPAQUE, 0xff, point + normal * 0.02, 0.05, light, 100.0);

            let diffuse = normal.dot(light).max(0.0);
            let shadow = if lit {
                1.0
            } else {
                0.22
            };
            let facing = if closest.is_front_face() {
                1.0
            } else {
                0.85
            };

            albedo * facing * (0.18 + 0.9 * diffuse) * shadow
        }
    };

    let image = get_rw_2d_f(push.output);
    unsafe { image.write(UVec2::new(id.x, id.y), Vec4::new(color.x, color.y, color.z, 1.0)) };
}
