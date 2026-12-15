"""Trace label boundaries through the original GLB triangles in centimetres."""

import json
import struct
from collections import defaultdict
from pathlib import Path

import numpy as np


def _triangles(config, vertex_count):
    path = Path(config)
    cfg = json.loads(path.read_text(encoding="utf-8-sig"))
    data = path.with_name(Path(cfg["glb"]).name).read_bytes()
    n = struct.unpack_from("<I", data, 12)[0]
    meta = json.loads(data[20 : 20 + n])
    primitive = meta["meshes"][0]["primitives"][0]
    if primitive.get("mode", 4) != 4 or "indices" not in primitive:
        raise ValueError("Expected indexed GLB triangles")
    acc = meta["accessors"][primitive["indices"]]
    view = meta["bufferViews"][acc["bufferView"]]
    dtype = np.dtype({5121: "u1", 5123: "<u2", 5125: "<u4"}[acc["componentType"]])
    count = acc["count"]
    offset = acc.get("byteOffset", 0)
    if (
        acc["type"] != "SCALAR"
        or "sparse" in acc
        or view["buffer"] != 0
        or count < 3
        or count % 3
        or offset < 0
        or offset + count * dtype.itemsize > view["byteLength"]
    ):
        raise ValueError("Invalid GLB triangle index accessor")
    start = 28 + n + view.get("byteOffset", 0) + offset
    indices = np.frombuffer(data, dtype, count, start)
    if indices.max() >= vertex_count:
        raise ValueError("GLB triangle index outside the vertex array")
    return indices.reshape(-1, 3)


def _paths(graph, points):
    """Split non-manifold junctions into unambiguous paths, then walk cycles."""
    ends = {v for v in graph if len(graph[v]) != 2}
    for start in sorted(ends) + sorted(graph.keys() - ends):
        while graph[start]:
            chain = [points[start]]
            cur = start
            while graph[cur]:
                nxt = min(graph[cur])
                graph[cur].remove(nxt)
                graph[nxt].remove(cur)
                chain.append(points[nxt])
                cur = nxt
                if cur == start or cur in ends:
                    break
            yield np.asarray(chain)


def interfaces(
    config, xyz, labels, *, faces=None
) -> dict[tuple[int, int], list[np.ndarray]]:
    """Each mixed edge contributes a midpoint shared by adjacent triangles.

    A three-label triangle contributes three arcs meeting at its barycentre.
    Matching uses vertex indices so close but disconnected sheets stay apart.
    """
    xyz = np.asarray(xyz, dtype=float)
    labels = np.asarray(labels)
    if xyz.shape != (len(labels), 3) or labels.ndim != 1:
        raise ValueError("Expected a label for each XYZ vertex")
    if faces is None:
        faces = _triangles(config, len(xyz))
    ids = labels[faces]
    mixed = (ids[:, 0] != ids[:, 1]) | (ids[:, 0] != ids[:, 2])
    graphs = defaultdict(lambda: defaultdict(set))
    points = {}
    for i, j, k in faces[mixed].tolist():
        if len({i, j, k}) < 3:
            continue
        cuts = []
        for a, b in ((i, j), (j, k), (k, i)):
            u, v = int(labels[a]), int(labels[b])
            if u == v:
                continue
            edge = (min(a, b), max(a, b))
            if edge not in points:
                points[edge] = (xyz[a] + xyz[b]) / 2
            cuts.append(((min(u, v), max(u, v)), edge))
        if len(cuts) == 2:
            centre = cuts.pop()[1]
        else:
            centre = tuple(sorted((i, j, k)))
            points[centre] = (xyz[i] + xyz[j] + xyz[k]) / 3
        for pair, node in cuts:
            graphs[pair][node].add(centre)
            graphs[pair][centre].add(node)

    def length(path):
        return np.linalg.norm(np.diff(path, axis=0), axis=1).sum()

    return {
        pair: sorted(_paths(graph, points), key=length, reverse=True)
        for pair, graph in sorted(graphs.items())
    }
