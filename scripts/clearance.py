"""Visual mesh checks, independent of the simplified collision primitives."""
import numpy as np
from scipy.spatial import ConvexHull


class MeshClearance:
    def __init__(self, model):
        self.base = model.body('base_link').id
        self.lidar, self.front, self.rear = [], [], []
        hulls = {}
        for geom, mesh in enumerate(model.geom_dataid):
            if mesh < 0 or model.geom_group[geom] != 2:
                continue
            body = model.body(model.geom_bodyid[geom]).name
            if model.mesh(mesh).name in ('base_0', 'base_1'):
                group = self.lidar
            elif body.startswith(('FL_', 'FR_')):
                group = self.front
            elif body.startswith(('RL_', 'RR_')):
                group = self.rear
            else:
                continue
            # Projection extrema are attained on the convex hull.
            if mesh not in hulls:
                start = model.mesh_vertadr[mesh]
                vertices = model.mesh_vert[start:start+model.mesh_vertnum[mesh]]
                hulls[mesh] = vertices[ConvexHull(vertices).vertices].astype(float)
            group.append((geom, hulls[mesh]))

    def measure(self, data):
        rotation = data.geom_xmat.reshape(-1, 3, 3)
        height = min(data.geom_xpos[g, 2] + (v @ rotation[g, 2]).min()
                     for g, v in self.lidar)
        # A positive body-X gap proves separation of every front/rear
        # triangle pair. A negative gap alone cannot prove a collision.
        axis = data.xmat[self.base].reshape(3, 3)[:, 0]
        center = data.geom_xpos @ axis
        local = rotation.transpose(0, 2, 1) @ axis
        front = min(center[g] + (v @ local[g]).min() for g, v in self.front)
        rear = max(center[g] + (v @ local[g]).max() for g, v in self.rear)
        return height, front - rear
