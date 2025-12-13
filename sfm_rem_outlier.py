import cv2
import numpy as np
from pathlib import Path
from sklearn.neighbors import NearestNeighbors
import matplotlib.pyplot as plt

def quaternion_to_rot(q):
    qw, qx, qy, qz = q
    n = np.linalg.norm([qw, qx, qy, qz])
    qw, qx, qy, qz = qw/n, qx/n, qy/n, qz/n

    R = np.array([
        [1 - 2*qy*qy - 2*qz*qz,   2*(qx*qy - qz*qw),     2*(qx*qz + qy*qw)],
        [2*(qx*qy + qz*qw),       1 - 2*qx*qx - 2*qz*qz, 2*(qy*qz - qx*qw)],
        [2*(qx*qz - qy*qw),       2*(qy*qz + qx*qw),     1 - 2*qx*qx - 2*qy*qy]
    ])
    return R

def load_eth3d_params():
    cameras_txt = "eth3d_params/cameras.txt"
    images_txt  = "eth3d_params/images.txt"

    K_dict = {}
    E_dict = {}

    with open(cameras_txt, "r") as f:
        for line in f:
            if not line.strip() or line.startswith("#"):
                continue
            d = line.split()
            cam_id = int(d[0])
            fx, fy, cx, cy = map(float, d[4:8])
            K = np.array([
                [fx, 0,  cx],
                [0,  fy, cy],
                [0,  0,  1]
            ])
            K_dict[cam_id] = K

    with open(images_txt, "r") as f:
        for line in f:
            if not line.strip() or line.startswith("#"):
                continue
            d = line.split()
            if len(d) != 10:
                continue

            img_id = int(d[0])
            qw, qx, qy, qz = map(float, d[1:5])
            tx, ty, tz     = map(float, d[5:8])
            cam_id = int(d[8])
            name   = d[9]

            R_wc = quaternion_to_rot([qw, qx, qy, qz])
            t_wc = np.array([tx, ty, tz])

            E_dict[img_id] = (R_wc, t_wc, cam_id, name)

    id_list = sorted(E_dict.keys())
    return K_dict, E_dict, id_list


def build_P(K, R_wc, t_wc):
    Rt = np.hstack((R_wc, t_wc.reshape(3,1)))
    return K @ Rt


def triangulate(P1, P2, pts1, pts2):
    pts4 = cv2.triangulatePoints(P1, P2, pts1.T, pts2.T)
    pts3 = (pts4[:3] / pts4[3]).T
    return pts3


def statistical_outlier_removal(points, k=20, std_ratio=2.0):
    if len(points) < k:
        return points

    nbrs = NearestNeighbors(n_neighbors=k+1).fit(points)
    distances, _ = nbrs.kneighbors(points)

    mean_d = np.mean(distances[:, 1:], axis=1)

    global_mean = np.mean(mean_d)
    global_std  = np.std(mean_d)

    threshold = global_mean + std_ratio * global_std
    mask = mean_d < threshold

    filtered = points[mask]
    print(f"SOR removed {len(points) - len(filtered)} outliers, kept {len(filtered)} points")
    return filtered

def write_ply(points, filename):
    with open(filename, "w") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {len(points)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("end_header\n")
        for p in points:
            f.write(f"{p[0]} {p[1]} {p[2]}\n")

def save_keypoints_image(img, kps, out_path):
    vis = cv2.drawKeypoints(img, kps, None, flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
    cv2.imwrite(str(out_path), vis)

def save_matches_image(imgA, kp1, imgB, kp2, matches, out_path, max_draw=100):
    matches_to_draw = matches[:max_draw]
    vis = cv2.drawMatches(imgA, kp1, imgB, kp2, matches_to_draw, None)
    cv2.imwrite(str(out_path), vis)

def save_inlier_outlier_matches(imgA, kp1, imgB, kp2, matches, inlier_mask, out_path, max_draw=150):
    inlier_matches  = [m for m, inl in zip(matches, inlier_mask) if inl][:max_draw]
    outlier_matches = [m for m, inl in zip(matches, inlier_mask) if not inl][:max_draw]

    vis_inliers = cv2.drawMatches(imgA, kp1, imgB, kp2, inlier_matches, None,
                                  matchColor=(0, 255, 0))  # green
    vis_outliers = cv2.drawMatches(imgA, kp1, imgB, kp2, outlier_matches, None,
                                   matchColor=(0, 0, 255))  # red

    h = max(vis_inliers.shape[0], vis_outliers.shape[0])
    w = max(vis_inliers.shape[1], vis_outliers.shape[1])
    canvas = np.zeros((h * 2, w, 3), dtype=np.uint8)
    canvas[:vis_inliers.shape[0], :vis_inliers.shape[1]] = vis_inliers
    canvas[h:h+vis_outliers.shape[0], :vis_outliers.shape[1]] = vis_outliers

    cv2.imwrite(str(out_path), canvas)

def save_pointcloud_snapshot(points, out_path, title="Point Cloud"):
    if points.shape[0] == 0:
        return
    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(points[:, 0], points[:, 1], points[:, 2], s=1)
    ax.set_title(title)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close(fig)

def main():
    print("Loading ETH3D camera + pose parameters...")
    K_dict, E_dict, id_list = load_eth3d_params()

    img_folder = Path("images")
    out_file   = "point_cloud_final.ply"
    viz_folder = Path("viz")
    viz_folder.mkdir(exist_ok=True)

    sift = cv2.SIFT_create()
    bf   = cv2.BFMatcher()

    all_pts = []
    incremental_pts = []

    pair_count = 0

    for i in range(len(id_list)):
        for j in range(i+1, len(id_list)):

            idA = id_list[i]
            idB = id_list[j]

            R1, t1, cam1, name1 = E_dict[idA]
            R2, t2, cam2, name2 = E_dict[idB]
            K  = K_dict[cam1]

            imgA_path = img_folder / Path(name1).name
            imgB_path = img_folder / Path(name2).name
            imgA = cv2.imread(str(imgA_path))
            imgB = cv2.imread(str(imgB_path))

            if imgA is None or imgB is None:
                print("Skipping missing:", name1, name2)
                continue

            pair_count += 1
            print(f"Matching pair {pair_count}: {name1}  <-->  {name2}")

            # 1) SIFT keypoints
            kp1, des1 = sift.detectAndCompute(imgA, None)
            kp2, des2 = sift.detectAndCompute(imgB, None)

            if pair_count <= 3:  
                save_keypoints_image(imgA, kp1, viz_folder / f"{pair_count:03d}_imgA_keypoints.png")
                save_keypoints_image(imgB, kp2, viz_folder / f"{pair_count:03d}_imgB_keypoints.png")

            if des1 is None or des2 is None:
                continue

            # 2) Raw kNN matches
            knn_matches = bf.knnMatch(des1, des2, k=2)

            # Lowe's ratio
            good = [m for m, n in knn_matches if m.distance < 0.75*n.distance]

            # Save raw vs good matches
            if pair_count <= 3:
                flat_matches = [m for pair in knn_matches for m in pair]
                save_matches_image(imgA, kp1, imgB, kp2, flat_matches,
                                   viz_folder / f"{pair_count:03d}_raw_matches.png")
                save_matches_image(imgA, kp1, imgB, kp2, good,
                                   viz_folder / f"{pair_count:03d}_good_matches.png")

            if len(good) < 12:
                continue

            pts1 = np.float32([kp1[m.queryIdx].pt for m in good])
            pts2 = np.float32([kp2[m.trainIdx].pt for m in good])

            # 3) RANSAC fundamental matrix
            F, mask = cv2.findFundamentalMat(pts1, pts2, cv2.FM_RANSAC)
            if mask is not None:
                mask = mask.ravel().astype(bool)
                inliers = mask
                pts1_in = pts1[inliers]
                pts2_in = pts2[inliers]

                # Visualize inliers vs outliers
                if pair_count <= 3:
                    save_inlier_outlier_matches(
                        imgA, kp1, imgB, kp2, good, inliers,
                        viz_folder / f"{pair_count:03d}_ransac_inliers_outliers.png"
                    )

                pts1 = pts1_in
                pts2 = pts2_in

            if pts1.shape[0] < 8:
                continue

            # 4) Triangulation
            P1 = build_P(K, R1, t1)
            P2 = build_P(K, R2, t2)

            pts3d = triangulate(P1, P2, pts1, pts2)
            pts3d = pts3d[np.isfinite(pts3d).all(axis=1)]

            if len(pts3d) > 0:
                all_pts.append(pts3d)
                incremental_pts.append(pts3d)

                # Occasionally save an incremental point cloud snapshot
                if pair_count in [1, 5, 10, 20, 40]:  # adjust based on dataset size
                    tmp = np.vstack(incremental_pts)
                    c = np.mean(tmp, axis=0)
                    tmp_centered = tmp - c
                    md = np.median(np.linalg.norm(tmp_centered, axis=1))
                    tmp_norm = tmp_centered / md
                    snap_path = viz_folder / f"cloud_after_pair_{pair_count:03d}.png"
                    save_pointcloud_snapshot(tmp_norm, snap_path,
                                             title=f"Point cloud after {pair_count} pairs")

    if not all_pts:
        print("No 3D points were triangulated.")
        return

    all_pts = np.vstack(all_pts)
    center = np.mean(all_pts, axis=0)
    all_pts -= center
    median_dist = np.median(np.linalg.norm(all_pts, axis=1))
    all_pts /= median_dist

    print("Final cloud size:", all_pts.shape[0])

    # Final cloud snapshot for slides
    save_pointcloud_snapshot(all_pts, viz_folder / "cloud_final.png",
                             title="Final normalized point cloud")

    write_ply(all_pts, out_file)
    print("Saved:", out_file)



if __name__ == "__main__":
    main()
