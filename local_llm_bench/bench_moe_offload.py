#!/usr/bin/env python3
"""
Benchmark de un MoE grande (p.ej. Qwen 35B-A3B / Qwen 4 35B) en GPU pequeña (8 GB)
con llama.cpp, buscando el mejor --n-cpu-moe para TU máquina.

Qué hace:
  1. Detecta specs: GPU/VRAM (nvidia-smi), RAM total, núcleos de CPU, SO.
  2. Calcula el techo teórico de tok/s (limitado por ancho de banda de memoria).
  3. Barre --n-cpu-moe (nº de capas cuyos expertos van a CPU) con llama-bench,
     de más offload a menos, hasta que la VRAM revienta (OOM).
  4. Imprime tabla prefill (pp) / generación (tg) y el comando óptimo de llama-server.

Uso:
  python bench_moe_offload.py --model ruta/al/modelo.gguf --llama-dir ruta/a/llama.cpp/bin
Opcional:
  --ram-bw 80        ancho de banda RAM en GB/s (DDR4-3200 dual ~45, DDR5-6000 dual ~80)
  --ctx 32768        contexto para la prueba de memoria
  --active-b 3       parámetros activos por token en miles de millones
"""
import argparse, json, os, platform, re, shutil, subprocess, sys


def sh(cmd, timeout=None):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return r.returncode, r.stdout + r.stderr
    except (FileNotFoundError, subprocess.TimeoutExpired) as e:
        return -1, str(e)


def detect_specs():
    s = {"os": f"{platform.system()} {platform.release()}", "cpu": platform.processor() or platform.machine(),
         "cores": os.cpu_count(), "ram_gb": None, "gpu": None, "vram_gb": None}
    # RAM
    try:
        if platform.system() == "Windows":
            import ctypes
            class MS(ctypes.Structure):
                _fields_ = [("l", ctypes.c_ulong), ("m", ctypes.c_ulong), ("t", ctypes.c_ulonglong),
                            ("a", ctypes.c_ulonglong), ("tp", ctypes.c_ulonglong), ("ap", ctypes.c_ulonglong),
                            ("tv", ctypes.c_ulonglong), ("av", ctypes.c_ulonglong), ("ae", ctypes.c_ulonglong)]
            m = MS(); m.l = ctypes.sizeof(MS); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            s["ram_gb"] = round(m.t / 2**30, 1)
        elif platform.system() == "Darwin":
            s["ram_gb"] = round(int(sh(["sysctl", "-n", "hw.memsize"])[1]) / 2**30, 1)
        else:
            with open("/proc/meminfo") as f:
                s["ram_gb"] = round(int(f.readline().split()[1]) / 2**20, 1)
    except Exception:
        pass
    # GPU
    rc, out = sh(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"])
    if rc == 0 and out.strip():
        name, mem = out.strip().splitlines()[0].rsplit(",", 1)
        s["gpu"], s["vram_gb"] = name.strip(), round(int(mem) / 1024, 1)
    return s


def theoretical(specs, model_gb, active_b, ram_bw):
    """Decodificación ~ limitada por bytes leídos por token / ancho de banda."""
    bpp = model_gb / 35.0                      # bytes/parámetro efectivos del cuant (≈ GB/B params)
    per_tok_gb = active_b * bpp                # GB leídos por token
    # Supuesto: ~70% de los pesos activos son expertos (en RAM), 30% atención/compartidos (en VRAM)
    t = (0.7 * per_tok_gb) / ram_bw + (0.3 * per_tok_gb) / 400.0  # 400 GB/s ≈ GPU 8GB gama media
    return per_tok_gb, 1.0 / t


def run_bench(bench, model, ncmoe, ctx, threads):
    cmd = [bench, "-m", model, "-ngl", "999", "--n-cpu-moe", str(ncmoe), "-fa", "1",
           "-ctk", "q8_0", "-ctv", "q8_0", "-p", "512", "-n", "128", "-r", "2",
           "-t", str(threads), "-o", "json"]
    rc, out = sh(cmd, timeout=900)
    if rc != 0:
        oom = bool(re.search(r"out of memory|cudaMalloc|failed to allocate|ggml_backend.*alloc", out, re.I))
        return None, ("OOM" if oom else out[-400:])
    try:
        data = json.loads(out[out.index("["):out.rindex("]") + 1])
    except ValueError:
        return None, out[-400:]
    res = {}
    for row in data:
        k = "pp" if row.get("n_prompt", 0) > 0 and row.get("n_gen", 0) == 0 else "tg"
        res[k] = row.get("avg_ts")
    return res, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--llama-dir", required=True, help="carpeta con llama-bench / llama-server")
    ap.add_argument("--ram-bw", type=float, default=None)
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--active-b", type=float, default=3.0)
    ap.add_argument("--max-layers", type=int, default=64)
    a = ap.parse_args()

    exe = ".exe" if platform.system() == "Windows" else ""
    bench = os.path.join(a.llama_dir, "llama-bench" + exe)
    if not os.path.exists(bench):
        bench = shutil.which("llama-bench") or sys.exit(f"No encuentro llama-bench en {a.llama_dir}")

    specs = detect_specs()
    model_gb = os.path.getsize(a.model) / 2**30
    print("=== SPECS ===")
    for k, v in specs.items():
        print(f"  {k:8}: {v}")
    print(f"  modelo  : {os.path.basename(a.model)} ({model_gb:.1f} GB)")
    if specs["ram_gb"] and specs["vram_gb"] and model_gb > specs["ram_gb"] + specs["vram_gb"] - 3:
        print("  ⚠ El modelo no cabe en RAM+VRAM: irá a disco (mmap) y será MUY lento. Usa un cuant más pequeño.")

    bw = a.ram_bw or 60.0
    per_tok, ceil = theoretical(specs, model_gb, a.active_b, bw)
    print(f"\n=== TECHO TEÓRICO (RAM {bw:.0f} GB/s{' supuesto' if not a.ram_bw else ''}) ===")
    print(f"  ~{per_tok:.2f} GB leídos/token -> techo generación ≈ {ceil:.0f} tok/s (sin decodificación especulativa)")

    threads = max(1, (specs["cores"] or 8) // 2)  # aprox núcleos físicos
    print(f"\n=== BARRIDO --n-cpu-moe (threads={threads}) ===")
    print(f"  {'ncmoe':>6} {'prefill tok/s':>14} {'gen tok/s':>10}")
    results, step = [], 4
    n = a.max_layers
    while n >= 0:
        r, err = run_bench(bench, a.model, n, a.ctx, threads)
        if r is None:
            print(f"  {n:>6} {'—':>14} {'—':>10}  ({'OOM: VRAM llena' if err == 'OOM' else 'error'})")
            if err != "OOM":
                print("   ", err.replace("\n", " ")[:300])
            break
        print(f"  {n:>6} {r.get('pp', 0):>14.1f} {r.get('tg', 0):>10.1f}")
        results.append((n, r))
        n -= step
    if not results:
        sys.exit("Ninguna configuración funcionó. Revisa que llama.cpp sea build CUDA/Vulkan y reciente.")

    best_n, best = max(results, key=lambda x: x[1].get("tg", 0))
    # dejamos 1 capa de margen respecto al mínimo que cabía, para el contexto largo
    safe_n = best_n + 2 if best_n == results[-1][0] else best_n
    print(f"\n=== RESULTADO ===")
    print(f"  Mejor: --n-cpu-moe {best_n}: prefill {best.get('pp', 0):.0f} tok/s, generación {best.get('tg', 0):.0f} tok/s")
    print(f"  Eficiencia vs techo teórico: {100 * best.get('tg', 0) / ceil:.0f}%")
    srv = os.path.join(a.llama_dir, "llama-server" + exe)
    print(f"\n  Comando recomendado (margen para contexto {a.ctx}):")
    print(f'  "{srv}" -m "{a.model}" -ngl 999 --n-cpu-moe {safe_n} -fa on -ctk q8_0 -ctv q8_0 '
          f"-c {a.ctx} -t {threads} --jinja --port 8080")


if __name__ == "__main__":
    main()
