import open3d as o3d
import numpy as np
import os
import time

INPUT = "Output/pointcloud.ply"
OUTPUT_DIR = "Output"

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 60)
print("FAST MESH RECONSTRUCTION")
print("=" * 60)

start = time.time()

print("Loading point cloud...")
pcd = o3d.io.read_point_cloud(INPUT)

print(f"Original Points : {len(pcd.points):,}")

# -------------------------------------------------
# Remove isolated noisy points
# -------------------------------------------------
print("Removing outliers...")
pcd, _ = pcd.remove_statistical_outlier(
    nb_neighbors=20,
    std_ratio=2.0
)

# -------------------------------------------------
# Downsample only if extremely dense
# -------------------------------------------------
if len(pcd.points) > 300000:
    print("Downsampling...")
    pcd = pcd.voxel_down_sample(voxel_size=0.0025)

print(f"Remaining Points : {len(pcd.points):,}")

# -------------------------------------------------
# Estimate normals
# -------------------------------------------------
print("Estimating normals...")

pcd.estimate_normals(
    search_param=o3d.geometry.KDTreeSearchParamHybrid(
        radius=0.01,
        max_nn=30
    )
)

pcd.orient_normals_consistent_tangent_plane(30)

# -------------------------------------------------
# Ball Pivoting Reconstruction
# -------------------------------------------------
print("Running Ball Pivoting...")

distances = pcd.compute_nearest_neighbor_distance()
avg = np.mean(distances)

radii = [
    avg * 2,
    avg * 4,
    avg * 8
]

mesh = o3d.geometry.TriangleMesh.create_from_point_cloud_ball_pivoting(
    pcd,
    o3d.utility.DoubleVector(radii)
)

# -------------------------------------------------
# Mesh cleanup
# -------------------------------------------------
print("Cleaning mesh...")

mesh.remove_duplicated_vertices()
mesh.remove_duplicated_triangles()
mesh.remove_degenerate_triangles()
mesh.remove_non_manifold_edges()
mesh.remove_unreferenced_vertices()

mesh.compute_vertex_normals()

# -------------------------------------------------
# Save
# -------------------------------------------------
ply_path = os.path.join(OUTPUT_DIR, "mesh.ply")
obj_path = os.path.join(OUTPUT_DIR, "mesh.obj")

o3d.io.write_triangle_mesh(ply_path, mesh)
o3d.io.write_triangle_mesh(obj_path, mesh)

print("=" * 60)
print("Finished")
print(f"Vertices : {len(mesh.vertices):,}")
print(f"Triangles: {len(mesh.triangles):,}")
print(f"Saved     : {ply_path}")
print(f"Saved     : {obj_path}")
print(f"Time      : {time.time()-start:.2f} sec")
print("=" * 60)