"""Optional CuPy PPD backend keeping active-voxel computation on GPU."""

from __future__ import annotations

import math
from time import perf_counter

import cupy as cp
import cupyx
from cupyx.scipy.ndimage import map_coordinates
import numpy as np

from ...nonlinear import NonlinearTensorResult
from dwi2cond_xp.core.transforms import fsl_voxel_to_scaled_mm

try:
    from numba import cuda

    _HAS_NUMBA_CUDA = True
except ImportError:
    cuda = None
    _HAS_NUMBA_CUDA = False


if _HAS_NUMBA_CUDA:

    @cuda.jit(device=True, inline=True, fastmath=False)
    def _cuda_det3(
        m00, m01, m02,
        m10, m11, m12,
        m20, m21, m22,
    ):
        return (
            m00 * (m11 * m22 - m12 * m21)
            - m01 * (m10 * m22 - m12 * m20)
            + m02 * (m10 * m21 - m11 * m20)
        )

    @cuda.jit(device=True, inline=True, fastmath=False)
    def _cuda_inv3_scalars(
        m00, m01, m02,
        m10, m11, m12,
        m20, m21, m22,
        det,
    ):
        inv_d = 1.0 / det
        return (
            (m11 * m22 - m12 * m21) * inv_d,
            (m02 * m21 - m01 * m22) * inv_d,
            (m01 * m12 - m02 * m11) * inv_d,
            (m12 * m20 - m10 * m22) * inv_d,
            (m00 * m22 - m02 * m20) * inv_d,
            (m02 * m10 - m00 * m12) * inv_d,
            (m10 * m21 - m11 * m20) * inv_d,
            (m01 * m20 - m00 * m21) * inv_d,
            (m00 * m11 - m01 * m10) * inv_d,
        )

    @cuda.jit(device=True, inline=True, fastmath=False)
    def _cuda_eigh3_jacobi_f64(d00, d01, d02, d11, d12, d22):
        scale = abs(d00)
        if abs(d01) > scale:
            scale = abs(d01)
        if abs(d02) > scale:
            scale = abs(d02)
        if abs(d11) > scale:
            scale = abs(d11)
        if abs(d12) > scale:
            scale = abs(d12)
        if abs(d22) > scale:
            scale = abs(d22)
        if scale == 0.0:
            return 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0

        inv_scale = 1.0 / scale
        a00 = d00 * inv_scale
        a01 = d01 * inv_scale
        a02 = d02 * inv_scale
        a11 = d11 * inv_scale
        a12 = d12 * inv_scale
        a22 = d22 * inv_scale

        v00, v10, v20 = 1.0, 0.0, 0.0
        v01, v11, v21 = 0.0, 1.0, 0.0
        v02, v12, v22 = 0.0, 0.0, 1.0

        for _sweep in range(15):
            if abs(a01) + abs(a02) + abs(a12) <= 1e-15:
                break
            if abs(a01) > 1e-16:
                tau = (a11 - a00) / (2.0 * a01)
                if abs(tau) > 1e8:
                    t = 0.5 / tau
                elif tau >= 0.0:
                    t = 1.0 / (tau + math.sqrt(1.0 + tau * tau))
                else:
                    t = -1.0 / (-tau + math.sqrt(1.0 + tau * tau))
                c = 1.0 / math.sqrt(1.0 + t * t)
                s = t * c
                t_apq = t * a01
                a00 -= t_apq
                a11 += t_apq
                a01 = 0.0
                na02 = c * a02 - s * a12
                na12 = s * a02 + c * a12
                a02, a12 = na02, na12
                nv00, nv01 = c * v00 - s * v01, s * v00 + c * v01
                nv10, nv11 = c * v10 - s * v11, s * v10 + c * v11
                nv20, nv21 = c * v20 - s * v21, s * v20 + c * v21
                v00, v01 = nv00, nv01
                v10, v11 = nv10, nv11
                v20, v21 = nv20, nv21
            if abs(a02) > 1e-16:
                tau = (a22 - a00) / (2.0 * a02)
                if abs(tau) > 1e8:
                    t = 0.5 / tau
                elif tau >= 0.0:
                    t = 1.0 / (tau + math.sqrt(1.0 + tau * tau))
                else:
                    t = -1.0 / (-tau + math.sqrt(1.0 + tau * tau))
                c = 1.0 / math.sqrt(1.0 + t * t)
                s = t * c
                t_apq = t * a02
                a00 -= t_apq
                a22 += t_apq
                a02 = 0.0
                na01 = c * a01 - s * a12
                na12 = s * a01 + c * a12
                a01, a12 = na01, na12
                nv00, nv02 = c * v00 - s * v02, s * v00 + c * v02
                nv10, nv12 = c * v10 - s * v12, s * v10 + c * v12
                nv20, nv22 = c * v20 - s * v22, s * v20 + c * v22
                v00, v02 = nv00, nv02
                v10, v12 = nv10, nv12
                v20, v22 = nv20, nv22
            if abs(a12) > 1e-16:
                tau = (a22 - a11) / (2.0 * a12)
                if abs(tau) > 1e8:
                    t = 0.5 / tau
                elif tau >= 0.0:
                    t = 1.0 / (tau + math.sqrt(1.0 + tau * tau))
                else:
                    t = -1.0 / (-tau + math.sqrt(1.0 + tau * tau))
                c = 1.0 / math.sqrt(1.0 + t * t)
                s = t * c
                t_apq = t * a12
                a11 -= t_apq
                a22 += t_apq
                a12 = 0.0
                na01 = c * a01 - s * a02
                na02 = s * a01 + c * a02
                a01, a02 = na01, na02
                nv01, nv02 = c * v01 - s * v02, s * v01 + c * v02
                nv11, nv12 = c * v11 - s * v12, s * v11 + c * v12
                nv21, nv22 = c * v21 - s * v22, s * v21 + c * v22
                v01, v02 = nv01, nv02
                v11, v12 = nv11, nv12
                v21, v22 = nv21, nv22

        l0 = a00 * scale
        l1 = a11 * scale
        l2 = a22 * scale
        if l0 > l1:
            l0, l1 = l1, l0
            v00, v01 = v01, v00
            v10, v11 = v11, v10
            v20, v21 = v21, v20
        if l1 > l2:
            l1, l2 = l2, l1
            v01, v02 = v02, v01
            v11, v12 = v12, v11
            v21, v22 = v22, v21
        if l0 > l1:
            l0, l1 = l1, l0
            v00, v01 = v01, v00
            v10, v11 = v11, v10
            v20, v21 = v21, v20
        return l0, l1, l2, v00, v10, v20, v01, v11, v21, v02, v12, v22

    @cuda.jit(cache=True, fastmath=False)
    def _fused_ppd_cuda_kernel(
        values,
        source_valid_u8,
        target_sampling,
        source_sampling,
        source_inverse,
        directions,
        dimensions,
        warp_halo,
        target_valid_u8,
        start,
        halo_start,
        full_nx,
        slab_nx,
        ny,
        nz,
        singular_tolerance,
        repeated_eigenvalue_tolerance,
        low_fa_threshold,
        literal_mode,
        store_matrices,
        tensor_out,
        valid_out_u8,
        det_out,
        fold_out_u8,
        near_out_u8,
        low_fa_out_u8,
        repeated_out_u8,
        invalid_out_u8,
        backward_out,
        forward_out,
        unsafe_flag,
    ):
        tid = cuda.grid(1)
        total = slab_nx * ny * nz
        if tid >= total:
            return
        gz = tid % nz
        tmp = tid // nz
        gy = tmp % ny
        lx = tmp // ny
        gx = start + lx
        hx = gx - halo_start

        snx = values.shape[0]
        sny = values.shape[1]
        snz = values.shape[2]

        gxm = gx - 1 if gx > 0 else 0
        gxp = gx + 1 if gx + 1 < full_nx else full_nx - 1
        hxm = gxm - halo_start
        hxp = gxp - halo_start
        inv_dx = 0.5 if (0 < gx < full_nx - 1) else 1.0

        ym = gy - 1 if gy > 0 else 0
        yp = gy + 1 if gy + 1 < ny else ny - 1
        inv_dy = 0.5 if (0 < gy < ny - 1) else 1.0

        zm = gz - 1 if gz > 0 else 0
        zp = gz + 1 if gz + 1 < nz else nz - 1
        inv_dz = 0.5 if (0 < gz < nz - 1) else 1.0

        w0 = float(warp_halo[hx, gy, gz, 0])
        w1 = float(warp_halo[hx, gy, gz, 1])
        w2 = float(warp_halo[hx, gy, gz, 2])
        mx = (
            target_sampling[0, 0] * gx
            + target_sampling[0, 1] * gy
            + target_sampling[0, 2] * gz
            + target_sampling[0, 3]
            + w0
            - source_sampling[0, 3]
        )
        my = (
            target_sampling[1, 0] * gx
            + target_sampling[1, 1] * gy
            + target_sampling[1, 2] * gz
            + target_sampling[1, 3]
            + w1
            - source_sampling[1, 3]
        )
        mz = (
            target_sampling[2, 0] * gx
            + target_sampling[2, 1] * gy
            + target_sampling[2, 2] * gz
            + target_sampling[2, 3]
            + w2
            - source_sampling[2, 3]
        )
        cx = source_inverse[0, 0] * mx + source_inverse[0, 1] * my + source_inverse[0, 2] * mz
        cy = source_inverse[1, 0] * mx + source_inverse[1, 1] * my + source_inverse[1, 2] * mz
        cz = source_inverse[2, 0] * mx + source_inverse[2, 1] * my + source_inverse[2, 2] * mz

        rx = int(math.floor(cx + 0.5)) if cx >= 0.0 else int(math.ceil(cx - 0.5))
        ry = int(math.floor(cy + 0.5)) if cy >= 0.0 else int(math.ceil(cy - 0.5))
        rz = int(math.floor(cz + 0.5)) if cz >= 0.0 else int(math.ceil(cz - 0.5))
        is_active = False
        if (
            target_valid_u8[lx, gy, gz] != 0
            and 0 <= rx < snx
            and 0 <= ry < sny
            and 0 <= rz < snz
        ):
            is_active = source_valid_u8[rx, ry, rz] != 0

        s0 = 0.0
        s1 = 0.0
        s2 = 0.0
        s3 = 0.0
        s4 = 0.0
        s5 = 0.0
        if -1.0 < cx < snx and -1.0 < cy < sny and -1.0 < cz < snz:
            ix0 = int(math.floor(cx))
            iy0 = int(math.floor(cy))
            iz0 = int(math.floor(cz))
            fx = cx - float(ix0)
            fy = cy - float(iy0)
            fz = cz - float(iz0)
            wx0 = 1.0 - fx
            wy0 = 1.0 - fy
            wz0 = 1.0 - fz
            ix1 = ix0 + 1
            iy1 = iy0 + 1
            iz1 = iz0 + 1
            x0_in = 0 <= ix0 < snx
            x1_in = 0 <= ix1 < snx
            y0_in = 0 <= iy0 < sny
            y1_in = 0 <= iy1 < sny
            z0_in = 0 <= iz0 < snz
            z1_in = 0 <= iz1 < snz
            w000 = wx0 * wy0 * wz0
            w001 = wx0 * wy0 * fz
            w010 = wx0 * fy * wz0
            w011 = wx0 * fy * fz
            w100 = fx * wy0 * wz0
            w101 = fx * wy0 * fz
            w110 = fx * fy * wz0
            w111 = fx * fy * fz
            if x0_in and y0_in and z0_in:
                s0 += float(values[ix0, iy0, iz0, 0]) * w000
                s1 += float(values[ix0, iy0, iz0, 1]) * w000
                s2 += float(values[ix0, iy0, iz0, 2]) * w000
                s3 += float(values[ix0, iy0, iz0, 3]) * w000
                s4 += float(values[ix0, iy0, iz0, 4]) * w000
                s5 += float(values[ix0, iy0, iz0, 5]) * w000
            if x0_in and y0_in and z1_in:
                s0 += float(values[ix0, iy0, iz1, 0]) * w001
                s1 += float(values[ix0, iy0, iz1, 1]) * w001
                s2 += float(values[ix0, iy0, iz1, 2]) * w001
                s3 += float(values[ix0, iy0, iz1, 3]) * w001
                s4 += float(values[ix0, iy0, iz1, 4]) * w001
                s5 += float(values[ix0, iy0, iz1, 5]) * w001
            if x0_in and y1_in and z0_in:
                s0 += float(values[ix0, iy1, iz0, 0]) * w010
                s1 += float(values[ix0, iy1, iz0, 1]) * w010
                s2 += float(values[ix0, iy1, iz0, 2]) * w010
                s3 += float(values[ix0, iy1, iz0, 3]) * w010
                s4 += float(values[ix0, iy1, iz0, 4]) * w010
                s5 += float(values[ix0, iy1, iz0, 5]) * w010
            if x0_in and y1_in and z1_in:
                s0 += float(values[ix0, iy1, iz1, 0]) * w011
                s1 += float(values[ix0, iy1, iz1, 1]) * w011
                s2 += float(values[ix0, iy1, iz1, 2]) * w011
                s3 += float(values[ix0, iy1, iz1, 3]) * w011
                s4 += float(values[ix0, iy1, iz1, 4]) * w011
                s5 += float(values[ix0, iy1, iz1, 5]) * w011
            if x1_in and y0_in and z0_in:
                s0 += float(values[ix1, iy0, iz0, 0]) * w100
                s1 += float(values[ix1, iy0, iz0, 1]) * w100
                s2 += float(values[ix1, iy0, iz0, 2]) * w100
                s3 += float(values[ix1, iy0, iz0, 3]) * w100
                s4 += float(values[ix1, iy0, iz0, 4]) * w100
                s5 += float(values[ix1, iy0, iz0, 5]) * w100
            if x1_in and y0_in and z1_in:
                s0 += float(values[ix1, iy0, iz1, 0]) * w101
                s1 += float(values[ix1, iy0, iz1, 1]) * w101
                s2 += float(values[ix1, iy0, iz1, 2]) * w101
                s3 += float(values[ix1, iy0, iz1, 3]) * w101
                s4 += float(values[ix1, iy0, iz1, 4]) * w101
                s5 += float(values[ix1, iy0, iz1, 5]) * w101
            if x1_in and y1_in and z0_in:
                s0 += float(values[ix1, iy1, iz0, 0]) * w110
                s1 += float(values[ix1, iy1, iz0, 1]) * w110
                s2 += float(values[ix1, iy1, iz0, 2]) * w110
                s3 += float(values[ix1, iy1, iz0, 3]) * w110
                s4 += float(values[ix1, iy1, iz0, 4]) * w110
                s5 += float(values[ix1, iy1, iz0, 5]) * w110
            if x1_in and y1_in and z1_in:
                s0 += float(values[ix1, iy1, iz1, 0]) * w111
                s1 += float(values[ix1, iy1, iz1, 1]) * w111
                s2 += float(values[ix1, iy1, iz1, 2]) * w111
                s3 += float(values[ix1, iy1, iz1, 3]) * w111
                s4 += float(values[ix1, iy1, iz1, 4]) * w111
                s5 += float(values[ix1, iy1, iz1, 5]) * w111

        g00 = (float(warp_halo[hxp, gy, gz, 0]) - float(warp_halo[hxm, gy, gz, 0])) * inv_dx
        g01 = (float(warp_halo[hx, yp, gz, 0]) - float(warp_halo[hx, ym, gz, 0])) * inv_dy
        g02 = (float(warp_halo[hx, gy, zp, 0]) - float(warp_halo[hx, gy, zm, 0])) * inv_dz
        g10 = (float(warp_halo[hxp, gy, gz, 1]) - float(warp_halo[hxm, gy, gz, 1])) * inv_dx
        g11 = (float(warp_halo[hx, yp, gz, 1]) - float(warp_halo[hx, ym, gz, 1])) * inv_dy
        g12 = (float(warp_halo[hx, gy, zp, 1]) - float(warp_halo[hx, gy, zm, 1])) * inv_dz
        g20 = (float(warp_halo[hxp, gy, gz, 2]) - float(warp_halo[hxm, gy, gz, 2])) * inv_dx
        g21 = (float(warp_halo[hx, yp, gz, 2]) - float(warp_halo[hx, ym, gz, 2])) * inv_dy
        g22 = (float(warp_halo[hx, gy, zp, 2]) - float(warp_halo[hx, gy, zm, 2])) * inv_dz

        dir0, dir1, dir2 = directions[0], directions[1], directions[2]
        sc0 = dir0 / dimensions[0]
        sc1 = dir1 / dimensions[1]
        sc2 = dir2 / dimensions[2]
        b00 = 1.0 + g00 * sc0
        b01 = g01 * sc1
        b02 = g02 * sc2
        b10 = g10 * sc0
        b11 = 1.0 + g11 * sc1
        b12 = g12 * sc2
        b20 = g20 * sc0
        b21 = g21 * sc1
        b22 = 1.0 + g22 * sc2
        det = _cuda_det3(b00, b01, b02, b10, b11, b12, b20, b21, b22)
        det_out[lx, gy, gz] = det
        is_fold = det <= 0.0
        is_near = abs(det) <= singular_tolerance
        fold_out_u8[lx, gy, gz] = 1 if is_fold else 0
        near_out_u8[lx, gy, gz] = 1 if is_near else 0

        if literal_mode:
            p00 = 1.0 + g00 * dir0
            p01 = g01 * dir1
            p02 = g02 * dir2
            p10 = g10 * dir0
            p11 = 1.0 + g11 * dir1
            p12 = g12 * dir2
            p20 = g20 * dir0
            p21 = g21 * dir1
            p22 = 1.0 + g22 * dir2
            pdet = _cuda_det3(p00, p01, p02, p10, p11, p12, p20, p21, p22)
            is_pfold = pdet <= 0.0
            is_pnear = abs(pdet) <= singular_tolerance
        else:
            p00, p01, p02 = b00, b01, b02
            p10, p11, p12 = b10, b11, b12
            p20, p21, p22 = b20, b21, b22
            pdet = det
            is_pfold = is_fold
            is_pnear = is_near

        pdet_finite = math.isfinite(pdet)
        has_inv = False
        f00 = f01 = f02 = 0.0
        f10 = f11 = f12 = 0.0
        f20 = f21 = f22 = 0.0
        if store_matrices:
            backward_out[lx, gy, gz, 0, 0] = p00
            backward_out[lx, gy, gz, 0, 1] = p01
            backward_out[lx, gy, gz, 0, 2] = p02
            backward_out[lx, gy, gz, 1, 0] = p10
            backward_out[lx, gy, gz, 1, 1] = p11
            backward_out[lx, gy, gz, 1, 2] = p12
            backward_out[lx, gy, gz, 2, 0] = p20
            backward_out[lx, gy, gz, 2, 1] = p21
            backward_out[lx, gy, gz, 2, 2] = p22
            if not is_pnear and pdet_finite:
                f00, f01, f02, f10, f11, f12, f20, f21, f22 = _cuda_inv3_scalars(
                    p00, p01, p02, p10, p11, p12, p20, p21, p22, pdet
                )
                has_inv = True
                forward_out[lx, gy, gz, 0, 0] = f00
                forward_out[lx, gy, gz, 0, 1] = f01
                forward_out[lx, gy, gz, 0, 2] = f02
                forward_out[lx, gy, gz, 1, 0] = f10
                forward_out[lx, gy, gz, 1, 1] = f11
                forward_out[lx, gy, gz, 1, 2] = f12
                forward_out[lx, gy, gz, 2, 0] = f20
                forward_out[lx, gy, gz, 2, 1] = f21
                forward_out[lx, gy, gz, 2, 2] = f22

        tensor_out[lx, gy, gz, 0] = 0.0
        tensor_out[lx, gy, gz, 1] = 0.0
        tensor_out[lx, gy, gz, 2] = 0.0
        tensor_out[lx, gy, gz, 3] = 0.0
        tensor_out[lx, gy, gz, 4] = 0.0
        tensor_out[lx, gy, gz, 5] = 0.0
        valid_out_u8[lx, gy, gz] = 0
        low_fa_out_u8[lx, gy, gz] = 0
        repeated_out_u8[lx, gy, gz] = 0
        invalid_out_u8[lx, gy, gz] = 0

        is_finite = (
            math.isfinite(s0)
            and math.isfinite(s1)
            and math.isfinite(s2)
            and math.isfinite(s3)
            and math.isfinite(s4)
            and math.isfinite(s5)
        )
        if not is_finite:
            invalid_out_u8[lx, gy, gz] = 1
            if is_active:
                unsafe_flag[0] = 1
            return

        is_zero = (
            s0 == 0.0
            and s1 == 0.0
            and s2 == 0.0
            and s3 == 0.0
            and s4 == 0.0
            and s5 == 0.0
        )
        bad_jac = (
            is_fold
            or is_near
            or is_pfold
            or is_pnear
            or not math.isfinite(det)
            or not math.isfinite(pdet)
        )
        if is_zero:
            repeated_out_u8[lx, gy, gz] = 1
            low_fa_out_u8[lx, gy, gz] = 1 if 0.0 < low_fa_threshold else 0
            if is_active:
                if bad_jac:
                    unsafe_flag[0] = 1
                else:
                    valid_out_u8[lx, gy, gz] = 1
            return

        l0, l1, l2, v00, v10, v20, v01, v11, v21, v02, v12, v22 = (
            _cuda_eigh3_jacobi_f64(s0, s1, s2, s3, s4, s5)
        )
        eig_scale = abs(l0)
        if abs(l1) > eig_scale:
            eig_scale = abs(l1)
        if abs(l2) > eig_scale:
            eig_scale = abs(l2)
        if eig_scale < 1.0:
            eig_scale = 1.0
        gap1 = abs(l2 - l1)
        gap0 = abs(l1 - l0)
        min_gap = gap1 if gap1 < gap0 else gap0
        repeated_out_u8[lx, gy, gz] = (
            1 if min_gap <= repeated_eigenvalue_tolerance * eig_scale else 0
        )
        mean_l = (l0 + l1 + l2) / 3.0
        dl0 = l0 - mean_l
        dl1 = l1 - mean_l
        dl2 = l2 - mean_l
        fa_num = dl0 * dl0 + dl1 * dl1 + dl2 * dl2
        fa_den = l0 * l0 + l1 * l1 + l2 * l2
        fa = math.sqrt(1.5 * fa_num / fa_den) if fa_den > 0.0 else 0.0
        low_fa_out_u8[lx, gy, gz] = 1 if fa < low_fa_threshold else 0

        if not is_active:
            return
        if bad_jac:
            unsafe_flag[0] = 1
            return

        if not has_inv:
            if is_pnear or not pdet_finite:
                unsafe_flag[0] = 1
                return
            f00, f01, f02, f10, f11, f12, f20, f21, f22 = _cuda_inv3_scalars(
                p00, p01, p02, p10, p11, p12, p20, p21, p22, pdet
            )

        e10, e11, e12 = v02, v12, v22
        e20, e21, e22 = v01, v11, v21
        m10 = f00 * e10 + f01 * e11 + f02 * e12
        m11 = f10 * e10 + f11 * e11 + f12 * e12
        m12 = f20 * e10 + f21 * e11 + f22 * e12
        m20 = f00 * e20 + f01 * e21 + f02 * e22
        m21 = f10 * e20 + f11 * e21 + f12 * e22
        m22 = f20 * e20 + f21 * e21 + f22 * e22
        n1 = math.sqrt(m10 * m10 + m11 * m11 + m12 * m12)
        n2 = math.sqrt(m20 * m20 + m21 * m21 + m22 * m22)
        if (
            not math.isfinite(n1)
            or not math.isfinite(n2)
            or n1 <= singular_tolerance
            or n2 <= singular_tolerance
        ):
            unsafe_flag[0] = 1
            return
        t10, t11, t12 = m10 / n1, m11 / n1, m12 / n1
        t20, t21, t22 = m20 / n2, m21 / n2, m22 / n2
        dot12 = t10 * t20 + t11 * t21 + t12 * t22
        p20_v = t20 - dot12 * t10
        p21_v = t21 - dot12 * t11
        p22_v = t22 - dot12 * t12
        np_norm = math.sqrt(p20_v * p20_v + p21_v * p21_v + p22_v * p22_v)
        if not math.isfinite(np_norm) or np_norm <= singular_tolerance:
            unsafe_flag[0] = 1
            return
        t20, t21, t22 = p20_v / np_norm, p21_v / np_norm, p22_v / np_norm
        e30 = e11 * e22 - e12 * e21
        e31 = e12 * e20 - e10 * e22
        e32 = e10 * e21 - e11 * e20
        t30 = t11 * t22 - t12 * t21
        t31 = t12 * t20 - t10 * t22
        t32 = t10 * t21 - t11 * t20

        r00 = t10 * e10 + t20 * e20 + t30 * e30
        r01 = t10 * e11 + t20 * e21 + t30 * e31
        r02 = t10 * e12 + t20 * e22 + t30 * e32
        r10 = t11 * e10 + t21 * e20 + t31 * e30
        r11 = t11 * e11 + t21 * e21 + t31 * e31
        r12 = t11 * e12 + t21 * e22 + t31 * e32
        r20 = t12 * e10 + t22 * e20 + t32 * e30
        r21 = t12 * e11 + t22 * e21 + t32 * e31
        r22 = t12 * e12 + t22 * e22 + t32 * e32

        u00 = r00 * s0 + r01 * s1 + r02 * s2
        u01 = r00 * s1 + r01 * s3 + r02 * s4
        u02 = r00 * s2 + r01 * s4 + r02 * s5
        u10 = r10 * s0 + r11 * s1 + r12 * s2
        u11 = r10 * s1 + r11 * s3 + r12 * s4
        u12 = r10 * s2 + r11 * s4 + r12 * s5
        u20 = r20 * s0 + r21 * s1 + r22 * s2
        u21 = r20 * s1 + r21 * s3 + r22 * s4
        u22 = r20 * s2 + r21 * s4 + r22 * s5

        tensor_out[lx, gy, gz, 0] = u00 * r00 + u01 * r01 + u02 * r02
        tensor_out[lx, gy, gz, 1] = u00 * r10 + u01 * r11 + u02 * r12
        tensor_out[lx, gy, gz, 2] = u00 * r20 + u01 * r21 + u02 * r22
        tensor_out[lx, gy, gz, 3] = u10 * r10 + u11 * r11 + u12 * r12
        tensor_out[lx, gy, gz, 4] = u10 * r20 + u11 * r21 + u12 * r22
        tensor_out[lx, gy, gz, 5] = u20 * r20 + u21 * r21 + u22 * r22
        valid_out_u8[lx, gy, gz] = 1


def synchronize() -> None:
    """Synchronize the current CUDA stream."""

    cp.cuda.get_current_stream().synchronize()


def tensor_matrix(values):
    """Expand ``(..., 6)`` symmetric tensors to ``(..., 3, 3)`` float64 matrices."""

    output = cp.empty(values.shape[:-1] + (3, 3), dtype=cp.float64)
    output[..., 0, 0] = values[..., 0]
    output[..., 0, 1] = output[..., 1, 0] = values[..., 1]
    output[..., 0, 2] = output[..., 2, 0] = values[..., 2]
    output[..., 1, 1] = values[..., 3]
    output[..., 1, 2] = output[..., 2, 1] = values[..., 4]
    output[..., 2, 2] = values[..., 5]
    return output


def gradient_float64(values):
    """Compute central/one-sided displacement finite differences in float64."""

    result = cp.empty(values.shape[:3] + (3, 3), dtype=cp.float64)
    field = values.astype(cp.float64, copy=False)
    for component in range(3):
        comp = field[..., component]
        for axis in range(3):
            inside = [slice(None)] * 3
            lower, upper = inside.copy(), inside.copy()
            inside[axis], lower[axis], upper[axis] = (
                slice(1, -1),
                slice(0, -2),
                slice(2, None),
            )
            result[..., component, axis][tuple(inside)] = (
                comp[tuple(upper)] - comp[tuple(lower)]
            ) * 0.5
            first, second = [slice(None)] * 3, [slice(None)] * 3
            first[axis], second[axis] = 0, 1
            result[..., component, axis][tuple(first)] = (
                comp[tuple(second)] - comp[tuple(first)]
            )
            first[axis], second[axis] = -1, -2
            result[..., component, axis][tuple(first)] = (
                comp[tuple(first)] - comp[tuple(second)]
            )
    return result


def jacobians(
    gradient,
    directions,
    dimensions,
    tolerance,
    *,
    compute_forward: bool = True,
    forward_mask=None,
):
    """Compute backward Jacobian, determinant, QA masks, and optional forward inverse."""

    backward = gradient * (directions / dimensions).reshape((1, 1, 1, 1, 3))
    for axis in range(3):
        backward[..., axis, axis] += 1.0
    determinant = cp.linalg.det(backward)
    fold = determinant <= 0
    near = cp.abs(determinant) <= tolerance
    if not compute_forward:
        return backward, None, determinant, fold, near
    selected = ~near & cp.isfinite(determinant)
    if forward_mask is not None:
        selected &= forward_mask
    forward = cp.full(backward.shape, cp.nan, dtype=cp.float64)
    if int(cp.count_nonzero(selected)):
        forward[selected] = cp.linalg.inv(backward[selected])
    return backward, forward, determinant, fold, near


def ppd_rotation(forward, eigenvectors, tolerance):
    """Compute right-handed PPD rotation matrices for a flat batch of active voxels."""

    first, second = eigenvectors[..., :, 2], eigenvectors[..., :, 1]
    mapped_first = cp.einsum("...ij,...j->...i", forward, first)
    mapped_second = cp.einsum("...ij,...j->...i", forward, second)
    first_norm = cp.linalg.norm(mapped_first, axis=-1)
    second_norm = cp.linalg.norm(mapped_second, axis=-1)
    stable = (
        cp.isfinite(first_norm)
        & cp.isfinite(second_norm)
        & (first_norm > tolerance)
        & (second_norm > tolerance)
    )
    target_first = cp.where(
        stable[..., None],
        mapped_first / cp.where(stable, first_norm, 1.0)[..., None],
        0.0,
    )
    target_second = cp.where(
        stable[..., None],
        mapped_second / cp.where(stable, second_norm, 1.0)[..., None],
        0.0,
    )
    projection = (
        target_second
        - cp.sum(target_first * target_second, axis=-1)[..., None] * target_first
    )
    projection_norm = cp.linalg.norm(projection, axis=-1)
    stable &= cp.isfinite(projection_norm) & (projection_norm > tolerance)
    projection = cp.where(
        stable[..., None],
        projection / cp.where(stable, projection_norm, 1.0)[..., None],
        projection,
    )
    source_frame = cp.stack((first, second, cp.cross(first, second)), axis=-1)
    target_frame = cp.stack(
        (target_first, projection, cp.cross(target_first, projection)), axis=-1
    )
    rotation = cp.einsum("...ij,...kj->...ik", target_frame, source_frame, optimize=True)
    return cp.where(stable[..., None, None], rotation, cp.nan), stable


class CudaPpdWorkspace:
    """Keep source tensor and geometry on GPU across consecutive x-slabs."""

    def __init__(
        self,
        tensor,
        source_affine,
        reference_shape,
        reference_affine,
        *,
        source_mask=None,
        source_voxel_sizes=None,
        reference_voxel_sizes=None,
    ):
        tensor = np.asarray(tensor, dtype=np.float32)
        if tensor.ndim != 4 or tensor.shape[-1] != 6:
            raise ValueError("tensor must have shape (x,y,z,6)")
        self.shape = tuple(int(v) for v in reference_shape)
        if len(self.shape) != 3 or min(self.shape) < 2:
            raise ValueError("Reference grid axes require at least two voxels")
        sampling = fsl_voxel_to_scaled_mm(
            self.shape, reference_affine, reference_voxel_sizes
        )
        source_sampling = fsl_voxel_to_scaled_mm(
            tensor.shape[:3], source_affine, source_voxel_sizes
        )
        source_valid = (
            np.any(tensor[..., :3] != 0, axis=-1)
            if source_mask is None
            else np.asarray(source_mask) != 0
        )
        if source_valid.shape != tensor.shape[:3]:
            raise ValueError("source mask must match tensor")
        self.has_nonfinite = not bool(np.all(np.isfinite(tensor)))
        start = perf_counter()
        self.values = cp.ascontiguousarray(cp.asarray(tensor))
        self.source_valid = cp.ascontiguousarray(cp.asarray(source_valid))
        self.target_sampling = cp.ascontiguousarray(cp.asarray(sampling))
        self.source_sampling = cp.ascontiguousarray(cp.asarray(source_sampling))
        self.source_inverse = cp.ascontiguousarray(cp.asarray(np.linalg.inv(source_sampling[:3, :3])))
        self.directions = cp.ascontiguousarray(cp.asarray(np.sign(np.diag(sampling)[:3])))
        self.dimensions = cp.asarray(np.abs(np.diag(sampling)[:3]))
        synchronize()
        self.source_upload_seconds = perf_counter() - start
        self.source_upload_bytes = (
            tensor.nbytes + source_valid.nbytes + 2 * sampling.nbytes + 9 * 8 + 6 * 8
        )

    def slab(
        self,
        displacement,
        start,
        stop,
        *,
        reference_mask=None,
        compatibility_mode="strict-fsl",
        jacobian_mode="physical",
        singular_tolerance=1e-8,
        repeated_eigenvalue_tolerance=1e-8,
        low_fa_threshold=0.05,
        return_jacobian_matrices: bool = True,
        profile: bool = False,
    ):
        """Process one x-slab on GPU, restricting rotation/einsum to active voxels."""

        if compatibility_mode not in ("strict-fsl", "robust") or jacobian_mode not in (
            "physical",
            "simnibs46-literal",
        ):
            raise ValueError("Unsupported compatibility/Jacobian mode")
        if not 0 <= start < stop <= self.shape[0]:
            raise ValueError("Slab is outside reference grid")
        for tolerance in (singular_tolerance, repeated_eigenvalue_tolerance):
            if not np.isfinite(tolerance) or tolerance <= 0:
                raise ValueError("Tolerances must be finite and positive")
        if not np.isfinite(low_fa_threshold) or low_fa_threshold < 0:
            raise ValueError("FA threshold must be finite and nonnegative")
        displacement = np.asarray(displacement)
        if displacement.dtype not in (np.float32, np.float64):
            displacement = displacement.astype(np.float64)
        if displacement.shape != self.shape + (3,):
            raise ValueError("Displacement shape mismatch")
        halo_start, halo_stop = max(0, start - 1), min(self.shape[0], stop + 1)
        halo = displacement[halo_start:halo_stop]
        if not np.all(np.isfinite(halo)):
            raise ValueError("Displacement must be finite")
        slab_shape = (stop - start,) + self.shape[1:]
        reference_valid = (
            np.ones(slab_shape, bool)
            if reference_mask is None
            else np.asarray(reference_mask[start:stop]) != 0
        )
        if profile:
            synchronize()
        total_start = perf_counter()
        warp = cp.asarray(halo)
        target_valid = cp.asarray(reference_valid)
        if profile:
            synchronize()
        uploaded = perf_counter()
        use_fused_cuda = _HAS_NUMBA_CUDA and hasattr(
            self.values, "__cuda_array_interface__"
        )
        if use_fused_cuda:
            slab_nx, ny, nz = slab_shape
            tensor = cp.empty(slab_shape + (6,), dtype=cp.float32)
            valid = cp.empty(slab_shape, dtype=bool)
            determinant = cp.empty(slab_shape, dtype=cp.float64)
            fold = cp.empty(slab_shape, dtype=bool)
            near = cp.empty(slab_shape, dtype=bool)
            low_fa = cp.empty(slab_shape, dtype=bool)
            repeated = cp.empty(slab_shape, dtype=bool)
            invalid = cp.empty(slab_shape, dtype=bool)
            if return_jacobian_matrices:
                backward = cp.empty(slab_shape + (3, 3), dtype=cp.float64)
                forward = cp.full(slab_shape + (3, 3), cp.nan, dtype=cp.float64)
            else:
                backward = cp.empty((1, 1, 1, 3, 3), dtype=cp.float64)
                forward = cp.empty((1, 1, 1, 3, 3), dtype=cp.float64)
            unsafe_flag = cp.zeros(1, dtype=cp.int32)
            total_voxels = slab_nx * ny * nz
            threads = 128
            blocks = (total_voxels + threads - 1) // threads
            stream_ptr = cp.cuda.get_current_stream().ptr
            if stream_ptr == 0:
                launcher = _fused_ppd_cuda_kernel[blocks, threads]
            else:
                launcher = _fused_ppd_cuda_kernel[
                    blocks, threads, cuda.external_stream(stream_ptr)
                ]
            launcher(
                cuda.as_cuda_array(self.values),
                cuda.as_cuda_array(self.source_valid.view(cp.uint8)),
                cuda.as_cuda_array(self.target_sampling),
                cuda.as_cuda_array(self.source_sampling),
                cuda.as_cuda_array(self.source_inverse),
                cuda.as_cuda_array(self.directions),
                cuda.as_cuda_array(self.dimensions),
                cuda.as_cuda_array(cp.ascontiguousarray(warp)),
                cuda.as_cuda_array(cp.ascontiguousarray(target_valid).view(cp.uint8)),
                int(start),
                int(halo_start),
                int(self.shape[0]),
                int(slab_nx),
                int(ny),
                int(nz),
                float(singular_tolerance),
                float(repeated_eigenvalue_tolerance),
                float(low_fa_threshold),
                jacobian_mode == "simnibs46-literal",
                bool(return_jacobian_matrices),
                cuda.as_cuda_array(tensor),
                cuda.as_cuda_array(valid.view(cp.uint8)),
                cuda.as_cuda_array(determinant),
                cuda.as_cuda_array(fold.view(cp.uint8)),
                cuda.as_cuda_array(near.view(cp.uint8)),
                cuda.as_cuda_array(low_fa.view(cp.uint8)),
                cuda.as_cuda_array(repeated.view(cp.uint8)),
                cuda.as_cuda_array(invalid.view(cp.uint8)),
                cuda.as_cuda_array(backward),
                cuda.as_cuda_array(forward),
                cuda.as_cuda_array(unsafe_flag),
            )
            arrays = dict(
                tensor=tensor,
                valid_mask=valid,
                backward_jacobian_determinant=determinant,
                fold_mask=fold,
                near_singular_mask=near,
                low_fa_mask=low_fa,
                repeated_eigenvalue_mask=repeated,
                invalid_tensor_mask=invalid,
            )
            if return_jacobian_matrices:
                arrays["backward_jacobian"] = backward
                arrays["forward_jacobian"] = forward
            unsafe_byte = unsafe_flag.astype(cp.uint8)
            if profile:
                synchronize()
            computed = perf_counter()
            metadata = [
                (name, value.shape, value.dtype, value.nbytes)
                for name, value in arrays.items()
            ]
            packed = cp.concatenate(
                [
                    cp.ascontiguousarray(value).view(cp.uint8).reshape(-1)
                    for value in arrays.values()
                ]
                + [unsafe_byte]
            )
            if profile:
                synchronize()
            packed_at = perf_counter()
            host = cp.asnumpy(packed)
            if profile:
                synchronize()
            downloaded = perf_counter()
        else:
            with cupyx.errstate(linalg="raise"):
                grid = cp.indices(slab_shape, dtype=cp.float64).reshape(3, -1)
                grid[0] += start
                target_mm = self.target_sampling[:3, :3] @ grid + self.target_sampling[:3, 3, None]
                core = warp[start - halo_start : stop - halo_start]
                coordinates = self.source_inverse @ (
                    target_mm + core.reshape(-1, 3).T - self.source_sampling[:3, 3, None]
                )
                rounded = cp.where(
                    coordinates >= 0,
                    cp.floor(coordinates + 0.5),
                    cp.ceil(coordinates - 0.5),
                ).astype(cp.int64)
                bounds = cp.asarray(self.values.shape[:3])[:, None]
                in_bounds = cp.all(rounded >= 0, axis=0) & cp.all(rounded < bounds, axis=0)
                clipped = cp.minimum(cp.maximum(rounded, 0), bounds - 1)
                sampled_source = (self.source_valid[tuple(clipped)] & in_bounds).reshape(
                    slab_shape
                )
                active = target_valid & sampled_source

                # Interpolate directly into float64 to avoid f64 -> f32 -> f64 ping-pong.
                sampled = cp.empty(slab_shape + (6,), dtype=cp.float64)
                for component in range(6):
                    sampled[..., component] = map_coordinates(
                        self.values[..., component],
                        coordinates,
                        output=cp.float64,
                        order=1,
                        mode="grid-constant",
                        cval=0,
                        prefilter=False,
                    ).reshape(slab_shape)
                if self.has_nonfinite:
                    # Preserve 0 * NaN/Inf propagation matching SciPy map_coordinates.
                    lower = cp.floor(coordinates).astype(cp.int64)
                    fraction = coordinates - lower
                    tainted = cp.zeros((coordinates.shape[1], 6), dtype=bool)
                    for dx in (0, 1):
                        for dy in (0, 1):
                            for dz in (0, 1):
                                corner = lower + cp.asarray((dx, dy, dz))[:, None]
                                inside = cp.all(corner >= 0, axis=0) & cp.all(
                                    corner < bounds, axis=0
                                )
                                clipped_corner = cp.minimum(
                                    cp.maximum(corner, 0), bounds - 1
                                )
                                pixel = self.values[tuple(clipped_corner)]
                                weight = (
                                    (fraction[0] if dx else 1 - fraction[0])
                                    * (fraction[1] if dy else 1 - fraction[1])
                                    * (fraction[2] if dz else 1 - fraction[2])
                                )
                                bad = cp.isnan(pixel) | (
                                    cp.isinf(pixel) & (weight[:, None] == 0)
                                )
                                tainted |= inside[:, None] & bad
                    sampled = cp.where(tainted.reshape(sampled.shape), cp.nan, sampled)

                gradient = gradient_float64(warp)[start - halo_start : stop - halo_start]
                backward, forward, determinant, fold, near = jacobians(
                    gradient,
                    self.directions,
                    self.dimensions,
                    singular_tolerance,
                    compute_forward=return_jacobian_matrices
                    or jacobian_mode == "physical",
                    forward_mask=None if return_jacobian_matrices else active,
                )
                ppd_fold, ppd_near = fold, near
                if jacobian_mode == "simnibs46-literal":
                    backward, forward, _, ppd_fold, ppd_near = jacobians(
                        gradient,
                        self.directions,
                        cp.ones(3, cp.float64),
                        singular_tolerance,
                        compute_forward=True,
                        forward_mask=None if return_jacobian_matrices else active,
                    )

                finite = cp.all(cp.isfinite(sampled), axis=-1)
                zero = finite & cp.all(sampled == 0, axis=-1)
                tensor = cp.zeros(slab_shape + (6,), dtype=cp.float32)
                low_fa = finite & (0.0 < low_fa_threshold)
                repeated = finite.copy()
                valid = cp.zeros(slab_shape, dtype=bool)
                unsafe = active & (~finite | fold | near | ppd_fold | ppd_near)

                # Restrict eigendecomposition and PPD rotation to active/nonzero finite voxels.
                # Run eigh once on selected_eigen and reuse eigenvectors for PPD rotation.
                selected_eigen = finite & ~zero
                active_zero = active & zero & ~fold & ~near & ~ppd_fold & ~ppd_near
                if int(cp.count_nonzero(active_zero)):
                    valid[active_zero] = True

                if int(cp.count_nonzero(selected_eigen)):
                    sel_matrices = tensor_matrix(sampled[selected_eigen])
                    sel_vals, sel_vecs = cp.linalg.eigh(sel_matrices)
                    scale = cp.maximum(cp.max(cp.abs(sel_vals), axis=-1), 1.0)
                    sel_rep = (
                        cp.minimum(
                            cp.abs(sel_vals[..., 2] - sel_vals[..., 1]),
                            cp.abs(sel_vals[..., 1] - sel_vals[..., 0]),
                        )
                        <= repeated_eigenvalue_tolerance * scale
                    )
                    mean = cp.mean(sel_vals, axis=-1)
                    numerator = cp.sum((sel_vals - mean[..., None]) ** 2, axis=-1)
                    denominator = cp.sum(sel_vals ** 2, axis=-1)
                    fa = cp.where(
                        denominator > 0,
                        cp.sqrt(1.5 * numerator / cp.where(denominator > 0, denominator, 1.0)),
                        0.0,
                    )
                    low_fa[selected_eigen] = fa < low_fa_threshold
                    repeated[selected_eigen] = sel_rep

                    # Subset directly from selected_eigen without re-running eigh.
                    rot_submask = (
                        active & ~fold & ~near & ~ppd_fold & ~ppd_near
                    )[selected_eigen]
                    if int(cp.count_nonzero(rot_submask)):
                        sel_idx = cp.argwhere(selected_eigen)
                        r_idx = sel_idx[rot_submask]
                        r_fwd = forward[r_idx[:, 0], r_idx[:, 1], r_idx[:, 2]]
                        r_vecs = sel_vecs[rot_submask]
                        r_mat = sel_matrices[rot_submask]
                        rot, stable = ppd_rotation(r_fwd, r_vecs, singular_tolerance)
                        unsafe_local = ~stable
                        if int(cp.count_nonzero(unsafe_local)):
                            ux = r_idx[unsafe_local]
                            unsafe[ux[:, 0], ux[:, 1], ux[:, 2]] = True
                        if int(cp.count_nonzero(stable)):
                            sr = rot[stable]
                            sm = r_mat[stable]
                            rotated = cp.einsum(
                                "...ij,...jk,...lk->...il", sr, sm, sr, optimize=True
                            )
                            rot6 = cp.stack(
                                (
                                    rotated[..., 0, 0],
                                    rotated[..., 0, 1],
                                    rotated[..., 0, 2],
                                    rotated[..., 1, 1],
                                    rotated[..., 1, 2],
                                    rotated[..., 2, 2],
                                ),
                                axis=-1,
                            ).astype(cp.float32)
                            sx = r_idx[stable]
                            tensor[sx[:, 0], sx[:, 1], sx[:, 2]] = rot6
                            valid[sx[:, 0], sx[:, 1], sx[:, 2]] = True

                invalid = ~finite
                arrays = dict(
                    tensor=tensor,
                    valid_mask=valid,
                    backward_jacobian_determinant=determinant,
                    fold_mask=fold,
                    near_singular_mask=near,
                    low_fa_mask=low_fa,
                    repeated_eigenvalue_mask=repeated,
                    invalid_tensor_mask=invalid,
                )
                if return_jacobian_matrices:
                    arrays["backward_jacobian"] = backward
                    arrays["forward_jacobian"] = forward
                unsafe_byte = cp.any(unsafe).astype(cp.uint8).reshape(1)
                if profile:
                    synchronize()
                computed = perf_counter()
                metadata = [
                    (name, value.shape, value.dtype, value.nbytes)
                    for name, value in arrays.items()
                ]
                packed = cp.concatenate(
                    [
                        cp.ascontiguousarray(value).view(cp.uint8).reshape(-1)
                        for value in arrays.values()
                    ]
                    + [unsafe_byte]
                )
                if profile:
                    synchronize()
                packed_at = perf_counter()
                host = cp.asnumpy(packed)
                if profile:
                    synchronize()
                downloaded = perf_counter()
        fields: dict[str, object] = {}
        offset = 0
        for name, shape, dtype, size in metadata:
            fields[name] = host[offset : offset + size].view(dtype).reshape(shape)
            offset += size
        if not return_jacobian_matrices:
            fields["backward_jacobian"] = None
            fields["forward_jacobian"] = None
        if compatibility_mode == "strict-fsl" and host[offset]:
            raise ValueError(
                "strict-fsl nonlinear PPD encountered an invalid tensor or Jacobian; "
                "use robust mode only when explicit zero-filling is intended"
            )
        return NonlinearTensorResult(**fields), dict(
            slab_upload_seconds=uploaded - total_start,
            compute_seconds=computed - uploaded,
            pack_seconds=packed_at - computed,
            download_seconds=downloaded - packed_at,
            chain_seconds=downloaded - total_start,
            slab_upload_bytes=halo.nbytes + reference_valid.nbytes,
            download_bytes=host.nbytes,
            numerical_download_calls=1,
            note="Active-voxel GPU PPD without intermediate synchronizations when profile=False.",
        )
