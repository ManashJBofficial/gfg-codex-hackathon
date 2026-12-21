# AskYourFootage Windows release notices

The AskYourFootage application license decision is pending. See the application README.

The release includes CPython and installed Python runtime packages. Distribution metadata and license texts are included with the respective bundled packages. Faster Whisper's small built-in Silero VAD asset is a runtime dependency; the CLIP, MiniLM and Whisper transcription weights are downloaded or imported separately. The desktop window uses pywebview and the installed Microsoft Edge WebView2 Runtime. The frontend uses the project's locked npm dependencies, with notices collected in `release-docs/FRONTEND-LICENSES.txt`. Offline API documentation includes Swagger UI and Redoc with their license files in `resources/api-docs`.

FFmpeg and FFprobe are separate executable programs from the Gyan Doshi FFmpeg 9.1 essentials build. The distributor's license, README, archive checksum, exact source revision and build/source references are in `resources/ffmpeg`. Before publishing a binary release, review the corresponding-source and notice requirements for FFmpeg and its linked components. See [FFmpeg license information](https://ffmpeg.org/legal.html).

The optional CUDA release contains the two NVIDIA cuBLAS redistributable DLLs from the pinned `nvidia-cublas-cu12` distribution in `requirements-gpu.txt`. Its vendor license text is included in `release-docs/cuda/`. Review the applicable NVIDIA redistribution terms before publishing. The NVIDIA device driver is supplied by the user's Windows installation.

The experimental Vulkan release builds whisper.cpp v1.9.5 and GGML from official commit `d1be6fde11ac6e0407606b4e42fe72d34add8037` under the MIT license. The release includes the upstream MIT license and source/archive reference under `resources/whisper-vulkan/`. The worker also uses upstream bundled cpp-httplib (MIT) and JSON for Modern C++ (MIT). Vulkan shader code is compiled into the backend DLL. The Vulkan loader and GPU driver are supplied by Windows and the hardware vendor. The GGML Large-v3-Turbo Q5 model is separately downloaded from the official MIT-licensed model repository; it is not included in the release.
