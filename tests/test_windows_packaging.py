"""Regression coverage for the minimized Windows CUDA release inventory."""
from pathlib import Path
from hashlib import sha256
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch


with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "packaging/windows"), *sys.path]):
    from cuda_libraries import cuda_data_files
    from verify_release import (inventory, validate_cuda_inventory, validate_cuda_mappings,
                                validate_vulkan_inventory, validate_vulkan_hashes, VULKAN_RUNTIME)


class WindowsPackagingTests(TestCase):
    def test_vulkan_inventory_requires_native_runtime_without_cuda_or_models(self):
        files = {f"_internal/resources/whisper-vulkan/{name}" for name in VULKAN_RUNTIME}
        validate_vulkan_inventory(files, vulkan=True)
        with self.assertRaises(RuntimeError):
            validate_vulkan_inventory(files - {"_internal/resources/whisper-vulkan/ggml-vulkan.dll"}, vulkan=True)
        with self.assertRaises(RuntimeError):
            validate_vulkan_inventory(files | {"_internal/ctranslate2/cudnn64_9.dll"}, vulkan=True)
        with self.assertRaises(RuntimeError):
            validate_vulkan_inventory(files, vulkan=False)

    def test_vulkan_runtime_hash_manifest_detects_tampering(self):
        with TemporaryDirectory() as temporary:
            bundle = Path(temporary)
            runtime = bundle / "_internal/resources/whisper-vulkan"
            runtime.mkdir(parents=True)
            names = VULKAN_RUNTIME - {"SHA256SUMS.txt"}
            for name in names:
                (runtime / name).write_bytes(name.encode())
            (runtime / "SHA256SUMS.txt").write_text("\n".join(
                f"{sha256(name.encode()).hexdigest()}  {name}" for name in sorted(names)), encoding="ascii")
            validate_vulkan_hashes(bundle)
            (runtime / "ggml-vulkan.dll").write_bytes(b"different")
            with self.assertRaises(RuntimeError):
                validate_vulkan_hashes(bundle)
    def test_cuda_inventory_requires_only_the_verified_pair(self):
        files = {
            "_internal/resources/cuda/cublas64_12.dll",
            "_internal/resources/cuda/cublasLt64_12.dll",
            "_internal/ctranslate2/ctranslate2.dll",
        }
        validate_cuda_inventory(files, cuda=True)
        for unexpected in ("_internal/resources/cuda/cudnn64_9.dll",
                           "_internal/nvidia/cudnn/bin/cudnn_adv64_9.dll",
                           "_internal/ctranslate2/cublas64_12.dll",
                           "_internal/nvcuda.dll",
                           "_internal/resources/cuda/include/cublas.h"):
            with self.subTest(unexpected=unexpected), self.assertRaises(RuntimeError):
                validate_cuda_inventory(files | {unexpected}, cuda=True)
        with self.assertRaises(RuntimeError):
            validate_cuda_inventory(files - {"_internal/resources/cuda/cublas64_12.dll"}, cuda=True)

    def test_cpu_inventory_preserves_existing_ctranslate2_loader(self):
        files = {"_internal/ctranslate2/cudnn64_9.dll", "_internal/ctranslate2/ctranslate2.dll"}
        validate_cuda_inventory(files, cuda=False)
        with self.assertRaises(RuntimeError):
            validate_cuda_inventory(files | {"_internal/nvidia/nvrtc64_120_0.dll"}, cuda=False)

    def test_cuda_mapping_accepts_system_driver_but_rejects_external_user_runtime(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            with patch.dict("os.environ", {"SystemRoot": str(root / "Windows")}):
                bundle = root / "app"
                driver = root / "Windows/System32/DriverStore/nvidia/nvcuda64.dll"
                cublas = bundle / "_internal/resources/cuda/cublas64_12.dll"
                validate_cuda_mappings({driver.name: str(driver), cublas.name: str(cublas)}, bundle)
                with self.assertRaisesRegex(RuntimeError, "external runtime DLL"):
                    validate_cuda_mappings({"cudnn64_9.dll": str(root / "toolkit/cudnn64_9.dll")}, bundle)

    def test_cublas_selection_ignores_unused_runtime_and_import_libraries(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "requirements-gpu.txt").write_text("nvidia-cublas-cu12==12.9.2.10\n")
            files = [Path("nvidia/cublas/bin") / name for name in (
                "cublas64_12.dll", "cublasLt64_12.dll", "nvblas64_12.dll", "cublas.lib")]
            files.append(Path("nvidia_cublas.dist-info/licenses/License.txt"))
            for file in files:
                target = root / file
                target.parent.mkdir(parents=True, exist_ok=True)
                target.touch()
            package = SimpleNamespace(version="12.9.2.10", files=files, locate_file=lambda file: root / file)
            with patch("cuda_libraries.distribution", return_value=package) as lookup:
                selected = cuda_data_files(root)
            lookup.assert_called_once_with("nvidia-cublas-cu12")
            self.assertEqual({Path(path).name for path, _ in selected},
                             {"cublas64_12.dll", "cublasLt64_12.dll", "License.txt"})

    def test_release_inventory_rejects_private_or_model_files(self):
        for relative in ("_internal/model.bin", "_internal/ggml-large-v3-turbo-q5_0.bin", "_internal/.env.local", "evidence/clip.txt", "recordings/clip.mp4",
                         "_internal/library.sqlite3"):
            with self.subTest(relative=relative), TemporaryDirectory() as temporary:
                bundle = Path(temporary)
                path = bundle / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
                with self.assertRaises(RuntimeError):
                    inventory(bundle)
