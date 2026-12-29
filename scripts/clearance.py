"""Visual mesh checks, independent of the simplified collision primitives."""
import numpy as np
from scipy.spatial import ConvexHull


class MeshClearance:
    def __init__(self, model):
        self.base = model.body('base_link').id
        self.lidar, self.front, self.rear = [], [], []
        self.shanks, self.thighs = [], []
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
            if group is self.rear:
                # calf_1 and its mirror wrap the spherical rubber foot.
                if model.mesh(mesh).name in ('calf_0', 'calf_mirror_0'):
                    self.shanks.append(group[-1])
                elif body.endswith('_thigh'):
                    self.thighs.append(group[-1])
        assert len(self.shanks) == 2 and len(self.thighs) == 4
        self.knees = [model.geom_bodyid[g] for g, _ in self.shanks]

    def rear_heights(self, data):
        """Lower of the two knee centers, shank meshes and thigh meshes, in m."""
        def lowest(group):
            return min(data.geom_xpos[g, 2] + (v @ data.geom_xmat[g, 6:9]).min()
                       for g, v in group)
        return data.xpos[self.knees, 2].min(), lowest(self.shanks), lowest(self.thighs)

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
