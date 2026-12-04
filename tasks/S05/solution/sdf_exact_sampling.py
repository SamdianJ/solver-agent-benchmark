# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Texture-SDF samplers for contact generation that interpolate in float32.

The ``*_hw`` samplers in :mod:`sdf_texture` let the texture unit blend the eight corner texels.
CUDA texture filtering computes its weights in 9-bit fixed point (8 fractional bits), so the
interpolated distance is constant over 1/256 of a voxel and then steps. A contact whose depth
comes from those samples jumps by up to a few hundredths of a voxel as a body moves, which a
stiff or position-based contact turns into chatter.

These replacements read the corner texels at texel centres (exact values) and blend them with
:func:`texture_sample_sdf`, so the distance is continuous and piecewise trilinear. Their
signatures match the hardware samplers they replace in the mesh-SDF narrow phase.

:func:`edge_interior_tolerance` is the margin by which an edge's interior minimum must undercut
both of its corners before the narrow phase emits it as a contact of its own.
"""

import warp as wp

from .sdf_texture import TextureSDFData, texture_sample_sdf


@wp.func
def texture_sample_sdf_exact(sdf: TextureSDFData, local_pos: wp.vec3) -> float:
    """Signed distance [m] at ``local_pos`` with float32 trilinear interpolation."""
    return texture_sample_sdf(sdf, local_pos)


@wp.func
def texture_sample_sdf_exact_pair(sdf: TextureSDFData, local_pos0: wp.vec3, local_pos1: wp.vec3) -> wp.vec2f:
    """Signed distances [m] at two points with float32 trilinear interpolation."""
    return wp.vec2f(texture_sample_sdf(sdf, local_pos0), texture_sample_sdf(sdf, local_pos1))


@wp.func
def texture_sample_sdf_exact_clamped(sdf: TextureSDFData, clamped: wp.vec3, diff_mag: float) -> float:
    """Signed distance [m] at a point already clamped to the SDF box, plus its out-of-box distance."""
    return texture_sample_sdf(sdf, clamped) + diff_mag


@wp.func
def texture_sample_sdf_grad_only_exact(sdf: TextureSDFData, local_pos: wp.vec3) -> wp.vec3:
    """Centred-difference SDF gradient over one voxel, from float32 trilinear samples.

    Same stencil and out-of-box convention as ``texture_sample_sdf_grad_only_hw``: outside the
    SDF box the gradient is the unit vector from the clamped boundary point to ``local_pos``.
    """
    clamped = wp.vec3(
        wp.clamp(local_pos[0], sdf.sdf_box_lower[0], sdf.sdf_box_upper[0]),
        wp.clamp(local_pos[1], sdf.sdf_box_lower[1], sdf.sdf_box_upper[1]),
        wp.clamp(local_pos[2], sdf.sdf_box_lower[2], sdf.sdf_box_upper[2]),
    )
    diff = local_pos - clamped
    if diff[0] != 0.0 or diff[1] != 0.0 or diff[2] != 0.0:
        diff_mag = wp.length(diff)
        if diff_mag > 0.0:
            return diff / diff_mag

    h_x = 0.5 / sdf.inv_sdf_dx[0]
    h_y = 0.5 / sdf.inv_sdf_dx[1]
    h_z = 0.5 / sdf.inv_sdf_dx[2]
    dx = texture_sample_sdf(sdf, local_pos + wp.vec3(h_x, 0.0, 0.0)) - texture_sample_sdf(
        sdf, local_pos - wp.vec3(h_x, 0.0, 0.0)
    )
    dy = texture_sample_sdf(sdf, local_pos + wp.vec3(0.0, h_y, 0.0)) - texture_sample_sdf(
        sdf, local_pos - wp.vec3(0.0, h_y, 0.0)
    )
    dz = texture_sample_sdf(sdf, local_pos + wp.vec3(0.0, 0.0, h_z)) - texture_sample_sdf(
        sdf, local_pos - wp.vec3(0.0, 0.0, h_z)
    )
    return wp.vec3(dx * sdf.inv_sdf_dx[0], dy * sdf.inv_sdf_dx[1], dz * sdf.inv_sdf_dx[2])


@wp.func
def edge_interior_tolerance(v0: wp.vec3, v1: wp.vec3) -> float:
    """Depth margin [SDF units] for an interior edge contact: 1e-5 of the edge length.

    Along a straight edge a planar SDF is linear, so its interior never undercuts both corners;
    Brent's interior point on such an edge only differs from them by rounding.
    """
    return 1.0e-5 * wp.length(v1 - v0)
