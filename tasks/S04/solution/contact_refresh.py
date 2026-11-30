"""Re-evaluate particle-shape contact geometry at the current VBD iterate.

The collision pipeline stores each particle-shape contact as a body-frame surface point
and a world-frame normal, both taken from the configuration it was called on. Holding
that linearization for a whole step puts the contact plane in the wrong place as soon as
the body rotates or the particle slides over a curved surface. This kernel keeps the
contact set but recomputes the closest surface point and the normal of every particle
record from the current particle position and the current body pose.
"""
import warp as wp

from ...geometry.kernels import (
    sdf_box,
    sdf_box_grad,
    sdf_capsule,
    sdf_capsule_grad,
    sdf_cone,
    sdf_cone_grad,
    sdf_cylinder,
    sdf_cylinder_grad,
    sdf_ellipsoid,
    sdf_ellipsoid_grad,
    sdf_plane,
    sdf_sphere,
    sdf_sphere_grad,
)
from ...geometry.types import Axis, GeoType


@wp.kernel
def refresh_particle_shape_contacts(
    contact_count: wp.array[int],
    contact_max: int,
    contact_indices: wp.array[wp.vec3i],
    contact_shape: wp.array[int],
    particle_q: wp.array[wp.vec3],
    body_q: wp.array[wp.transform],
    shape_body: wp.array[int],
    shape_transform: wp.array[wp.transform],
    shape_type: wp.array[int],
    shape_scale: wp.array[wp.vec3],
    # outputs
    contact_body_pos: wp.array[wp.vec3],
    contact_body_vel: wp.array[wp.vec3],
    contact_normal: wp.array[wp.vec3],
):
    i = wp.tid()
    if i >= wp.min(contact_count[0], contact_max):
        return
    record = contact_indices[i]
    if record[1] != -1:
        return  # full-surface edge and face records keep their detection geometry

    shape = contact_shape[i]
    body = shape_body[shape]
    X_wb = wp.transform_identity()
    if body >= 0:
        X_wb = body_q[body]
    X_bs = shape_transform[shape]
    X_ws = wp.transform_multiply(X_wb, X_bs)
    x_local = wp.transform_point(wp.transform_inverse(X_ws), particle_q[record[0]])

    geo = shape_type[shape]
    scale = shape_scale[shape]
    d = float(0.0)
    n = wp.vec3(0.0)
    if geo == GeoType.SPHERE:
        d = sdf_sphere(x_local, scale[0])
        n = sdf_sphere_grad(x_local, scale[0])
    elif geo == GeoType.BOX:
        d = sdf_box(x_local, scale[0], scale[1], scale[2])
        n = sdf_box_grad(x_local, scale[0], scale[1], scale[2])
    elif geo == GeoType.CAPSULE:
        d = sdf_capsule(x_local, scale[0], scale[1], int(Axis.Z))
        n = sdf_capsule_grad(x_local, scale[0], scale[1], int(Axis.Z))
    elif geo == GeoType.CYLINDER:
        d = sdf_cylinder(x_local, scale[0], scale[1], int(Axis.Z), -1.0, scale[2])
        n = sdf_cylinder_grad(x_local, scale[0], scale[1], int(Axis.Z), -1.0, scale[2])
    elif geo == GeoType.CONE:
        d = sdf_cone(x_local, scale[0], scale[1], int(Axis.Z))
        n = sdf_cone_grad(x_local, scale[0], scale[1], int(Axis.Z))
    elif geo == GeoType.ELLIPSOID:
        d = sdf_ellipsoid(x_local, scale)
        n = sdf_ellipsoid_grad(x_local, scale)
    elif geo == GeoType.PLANE:
        d = sdf_plane(x_local, scale[0] * 0.5, scale[1] * 0.5)
        n = wp.vec3(0.0, 0.0, 1.0)
    else:
        return  # meshes, SDF volumes and height fields keep their detection geometry

    if wp.length(n) < 0.5:
        return  # degenerate gradient (query at a medial point); keep the detection record

    contact_body_pos[i] = wp.transform_point(X_bs, x_local - n * d)
    contact_body_vel[i] = wp.vec3(0.0)
    contact_normal[i] = wp.transform_vector(X_ws, n)
