# CSCI5561_FinalProject (Vision-Based 3D Perception Pipeline (Monocular) )

## References

This project builds on well-established methods in multi-view geometry and feature-based 3D reconstruction.

- Lowe, D. G. "Distinctive Image Features from Scale-Invariant Keypoints."
  International Journal of Computer Vision, 2004.
- Hartley, R. and Zisserman, A. *Multiple View Geometry in Computer Vision*, Cambridge University Press.
- ETH3D Dataset: https://www.eth3d.net/
- OpenCV Library (SIFT, RANSAC, triangulation):
  https://docs.opencv.org/
- Scikit-learn NearestNeighbors (Statistical Outlier Removal):
  https://scikit-learn.org/

## Link to the PPT, Presentation Video, and Visualization folder is available here:
https://drive.google.com/drive/folders/1Yc093UxSLNy9Za9JMvarWSSSuy8PHz6I?usp=drive_link

## Project Workflow and Code Organization

This project implements a feature-based sparse 3D reconstruction pipeline using a calibrated monocular image sequence from the ETH3D dataset. The workflow and repository structure are organized as follows.

## Dataset and Inputs

eth3d_params/
Contains the camera intrinsic and extrinsic parameters provided with the ETH3D dataset.

Intrinsics are loaded from cameras.txt and define the camera calibration matrix.

Extrinsics are loaded from images.txt and provide per-image camera poses in the form of quaternion rotation and translation vectors.

images/
Contains all 26 input images from the ETH3D indoor dataset used for reconstruction. These images are processed pairwise throughout the pipeline.

## Reconstruction Pipeline

The main reconstruction logic is implemented in sfm_rem_outlier.py, which executes the following steps:

SIFT Feature Detection
Scale-Invariant Feature Transform (SIFT) keypoints and descriptors are detected independently in each image to obtain robust local features that are invariant to scale and rotation.

Feature Matching with Lowe’s Ratio Test
Feature descriptors are matched across image pairs using k-nearest neighbors (kNN). Lowe’s ratio test is applied to filter ambiguous matches and retain reliable correspondences.

Geometric Outlier Removal using RANSAC
A fundamental matrix is estimated using RANSAC to enforce epipolar geometry. Matches inconsistent with the estimated model are rejected as outliers, leaving only geometrically valid correspondences.

Triangulation of 3D Points
Using the known camera intrinsics and extrinsics, 3D points are triangulated from inlier feature correspondences across image pairs.

Point Cloud Normalization and Cleaning
The accumulated 3D points are normalized for scale and centered. Additional statistical outlier removal is applied to eliminate noisy or isolated points.

## Outputs

pointclouds/
Contains all intermediate and final 3D point clouds generated during the experiments, including cleaned and normalized reconstructions exported in PLY format.

## Entry Point

sfm_rem_outlier.py
Main executable script that orchestrates the full pipeline, from loading camera parameters and images to generating and exporting the final point cloud.
