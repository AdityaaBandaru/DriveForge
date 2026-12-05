"""DriveForge: choosing 25% of a ten-sweep LiDAR cloud for a frozen CenterPoint detector.

The default pipeline is in driveforge.config (keyframe-first + 0.25 m voxel
coverage, CUDA selector with a NumPy fallback). Submodules are imported
explicitly so that the detector interpreter loads only what it needs.
"""
__version__ = "1.0.0"
