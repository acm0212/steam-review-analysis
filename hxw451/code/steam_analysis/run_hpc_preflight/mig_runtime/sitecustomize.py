import os

# Keep Slurm's MIG UUID binding and use CUDA's logical-device enumeration.
if os.environ.get("CUDA_VISIBLE_DEVICES", "").startswith("MIG-"):
    from vllm import platforms

    def cuda_runtime_platform():
        return "vllm.platforms.cuda.NonNvmlCudaPlatform"

    platforms.resolve_current_platform_cls_qualname = cuda_runtime_platform
