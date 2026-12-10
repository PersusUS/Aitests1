# Benchmark MoE 35B en GPU de 8 GB

1. Descarga llama.cpp (release reciente, build **CUDA** si tienes NVIDIA): https://github.com/ggml-org/llama.cpp/releases
2. Descarga el GGUF del modelo (Qwen 4 35B o Qwen3.6-35B-A3B) en **Q4_K_M** (~20 GB). Necesitas RAM + VRAM > tamaño del archivo + ~3 GB.
3. Ejecuta:
   ```
   python bench_moe_offload.py --model C:\modelos\qwen-35b-Q4_K_M.gguf --llama-dir C:\llama.cpp --ram-bw 80
   ```
   `--ram-bw`: DDR4-3200 dual ≈ 45, DDR5-5600 dual ≈ 75, DDR5-6400 dual ≈ 90.
4. Pásale la salida completa a Perseo.
