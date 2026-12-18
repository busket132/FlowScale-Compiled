# OSFG D3D12 CI Patch (FlowIFRNet / FSNW v7)

1. Unzip this archive directly into the root of your `FlowScaleGit` repo (overwrite existing files).
2. Commit and `git push` to GitHub.
3. Open GitHub -> Actions -> latest **CI** run -> download **FlowScale-win64** artifact.
4. Extract `FlowScale-win64.zip` and copy `D:\Model_data\runs\ifrnet_v1\neural_hlsl_weights.bin` next to `FlowScale.exe`.
5. Run `FlowScale.exe` with **Neural HLSL** enabled and **Flow scale = 50% or 60%**.
