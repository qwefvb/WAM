"""增量重算 npz 的 grid 字段为四层 drivable 栅格（v4 导出的栅格
是全层，LANE_CONNECTOR 不在 ROADBLOCK 面内导致系统性偏差，2026-09-14）。

用法：uv run python tools/rasterize_drivable.py <cache_root> <tensor_root>
就地更新每个 npz 的 grid（band/origin/res 不变，origin 取自 npz）。
"""
import sys
import pickle
import lzma
from pathlib import Path

import numpy as np
from shapely.ops import unary_union
from shapely.vectorized import contains as vcontains

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "../../cache/sources/navsim"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "../../cache/sources/nuplan-devkit"))

from tools.extract_navsim_cache import GRID_RES, GRID_HALF, load_cache  # noqa: E402


def main(cache_root: str, tensor_root: str) -> None:
    from nuplan.common.maps.abstract_map import SemanticMapLayer
    drivable_layers = (SemanticMapLayer.ROADBLOCK, SemanticMapLayer.INTERSECTION,
                       SemanticMapLayer.DRIVABLE_AREA, SemanticMapLayer.CARPARK_AREA)
    done = 0
    for npz_path in sorted(Path(tensor_root).rglob("*.npz")):
        z = dict(np.load(npz_path, allow_pickle=True))
        origin = z["grid_origin"]
        token = npz_path.stem
        # 找对应 cache
        cache_path = next(Path(cache_root).rglob(f"{token}/metric_cache.pkl"), None)
        if cache_path is None:
            print("missing cache for", token)
            continue
        cache = load_cache(cache_path)
        layers = (SemanticMapLayer.ROADBLOCK, SemanticMapLayer.INTERSECTION,
                  SemanticMapLayer.DRIVABLE_AREA, SemanticMapLayer.CARPARK_AREA)
        geoms = [g for g, t in zip(cache.drivable_area_map._geometries, cache.drivable_area_map.map_types)
                 if t in layers]
        n = int(2 * GRID_HALF / GRID_RES)
        xs = origin[0] + (np.arange(n) + 0.5 - n / 2) * GRID_RES
        ys = origin[1] + (np.arange(n) + 0.5 - n / 2) * GRID_RES
        gx, gy = np.meshgrid(xs, ys)
        px, py = gx.ravel(), gy.ravel()
        inside = np.zeros(px.shape, dtype=bool)
        for g in geoms:
            inside |= vcontains(g, px, py)
        boundary = unary_union([g.boundary for g in geoms])
        band = vcontains(boundary.buffer(0.4 + GRID_RES * 0.354 * 2), px, py)
        grid = np.zeros(px.shape, dtype=np.uint8)
        grid[inside] = 1
        grid[band] = 2
        z["grid"] = grid.reshape(n, n)
        np.savez_compressed(npz_path, **z)
        done += 1
        if done % 200 == 0:
            print("done", done, flush=True)
    print("total", done)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cache_root")
    ap.add_argument("tensor_root")
    a = ap.parse_args()
    main(a.cache_root, a.tensor_root)
