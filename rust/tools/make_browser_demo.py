#!/usr/bin/env python3
"""Build a single-file, fully offline browser demo for the splatmesh wasm module.

The resulting HTML embeds the wasm-bindgen glue, the wasm bytes (base64) and a
vendored Three.js build, so it runs from `file://` with no server, no network and
no uploads.

Requires a matching `wasm-bindgen` CLI, e.g.:
    cargo install wasm-bindgen-cli --version 0.2.130
"""
from __future__ import annotations

import argparse
import base64
import pathlib
import subprocess
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]


def build(args: argparse.Namespace) -> pathlib.Path:
    wasm = pathlib.Path(args.wasm)
    if not wasm.is_file():
        raise SystemExit(
            f"missing wasm: {wasm}\n"
            "build it first, e.g. cargo build -p splatmesh-wasm "
            "--profile small --target wasm32-unknown-unknown"
        )
    three = pathlib.Path(args.three_js)
    if not three.is_file():
        raise SystemExit(
            f"missing Three.js bundle: {three}\n"
            "see tools/vendor/README.md"
        )

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(
            [args.wasm_bindgen, "--target", "no-modules", "--out-dir", tmp, str(wasm)],
            check=True,
        )
        glue = pathlib.Path(tmp, "splatmesh_wasm.js").read_text(encoding="utf-8")
        bg_wasm = pathlib.Path(tmp, "splatmesh_wasm_bg.wasm").read_bytes()

    three_js = three.read_text(encoding="utf-8").replace("</script", "<\\/script")
    glue = glue.replace("</script", "<\\/script")
    encoded = base64.b64encode(bg_wasm).decode("ascii")

    html = (
        TEMPLATE.replace("__THREE_JS__", three_js)
        .replace("__GLUE__", glue)
        .replace("__WASM_BASE64__", encoded)
    )
    out.write_text(html, encoding="utf-8")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--wasm",
        default=str(ROOT / "target/wasm32-unknown-unknown/release/splatmesh_wasm.wasm"),
        help="path to the splatmesh_wasm.wasm module",
    )
    parser.add_argument(
        "--wasm-bindgen",
        default="wasm-bindgen",
        help="wasm-bindgen CLI (must match the crate version)",
    )
    parser.add_argument(
        "--three-js",
        default=str(ROOT / "tools/vendor/three.min.js"),
        help="vendored Three.js UMD build",
    )
    parser.add_argument(
        "--out",
        default=str(ROOT / "dist/browser/index.html"),
        help="output HTML path",
    )
    args = parser.parse_args()
    out = build(args)
    print(f"wrote {out} ({out.stat().st_size / 1024:.0f} KiB)")


TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>splatmesh — in-browser test</title>
<style>
  :root {
    color-scheme: light dark;
    --bg: #f6f7f9; --card: #fff; --ink: #111; --muted: #667085;
    --accent: #2563eb; --green: #16a34a; --border: #e4e7ec; --error: #dc2626;
  }
  @media (prefers-color-scheme: dark) {
    :root { --bg: #0f1115; --card: #171a21; --ink: #e8eaed; --muted: #98a2b3;
            --border: #2a2f39; }
  }
  * { box-sizing: border-box; }
  [hidden] { display: none !important; }
  body { margin: 0; background: var(--bg); color: var(--ink);
         font: 15px/1.55 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; }
  main { max-width: 820px; margin: 44px auto; padding: 0 20px; }
  h1 { font-size: 22px; margin: 0 0 4px; display: flex; align-items: center; gap: 10px; }
  .badge { font-size: 12px; font-weight: 600; color: var(--muted);
           border: 1px solid var(--border); border-radius: 999px; padding: 1px 8px; }
  .sub { color: var(--muted); margin: 0 0 24px; }
  .card { background: var(--card); border: 1px solid var(--border);
          border-radius: 12px; padding: 18px; margin-bottom: 16px; }
  label { display: block; font-size: 13px; color: var(--muted); }
  input[type=number], input[type=file] {
    width: 100%; margin-top: 5px; padding: 8px; color: var(--ink);
    border: 1px solid var(--border); border-radius: 8px; background: transparent;
  }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(135px, 1fr));
          gap: 12px; margin-top: 16px; }
  .check { align-self: end; display: flex; gap: 8px; align-items: center;
           color: var(--ink); }
  .file-name { margin-top: 7px; font-size: 13px; color: var(--muted); }
  button { margin-top: 16px; padding: 10px 18px; border: 0; border-radius: 8px;
           background: var(--accent); color: #fff; font-weight: 600;
           font-size: 15px; cursor: pointer; }
  button:disabled { opacity: .45; cursor: not-allowed; }
  #status { margin-top: 12px; min-height: 21px; font-size: 14px; color: var(--muted); }
  #status.error { color: var(--error); }
  pre { white-space: pre-wrap; margin: 0 0 14px;
        font: 13px/1.55 ui-monospace, SFMono-Regular, Menlo, monospace; }
  a#download { display: inline-block; padding: 9px 16px; border-radius: 8px;
               background: var(--green); color: #fff; font-weight: 600;
               text-decoration: none; }
  details { color: var(--muted); font-size: 13px; }
  code { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }

  /* ---- 3D viewer ---- */
  .viewer-wrap {
    position: relative; width: 100%; height: 440px; margin-bottom: 16px;
    border: 1px solid var(--border); border-radius: 10px; overflow: hidden;
    background: radial-gradient(circle at 50% 28%, #2b3645 0%, #0f1115 72%);
    touch-action: none; cursor: grab;
  }
  .viewer-wrap canvas { position: absolute; inset: 0; width: 100%; height: 100%;
                        display: block; }
  .viewer-hint { position: absolute; left: 12px; bottom: 10px; z-index: 3;
                 color: rgba(255,255,255,.62); font-size: 12px; pointer-events: none; }
  .viewer-reset { position: absolute; top: 10px; right: 10px; z-index: 3;
                  margin: 0; padding: 6px 10px; font-size: 12px; line-height: 1;
                  color: #fff; background: rgba(255,255,255,.12);
                  border: 1px solid rgba(255,255,255,.22); border-radius: 7px;
                  cursor: pointer; }
  .viewer-reset:hover { background: rgba(255,255,255,.20); }
  .viewer-error { position: absolute; inset: 0; z-index: 4; display: flex;
                  align-items: center; justify-content: center; padding: 20px;
                  text-align: center; color: #fca5a5;
                  background: rgba(15,17,21,.92); }
  @media (max-width: 620px) { .viewer-wrap { height: 330px; } }
</style>
</head>
<body>
<main>
  <h1>splatmesh <span id="version" class="badge"></span></h1>
  <p class="sub">Gaussian splats → triangle mesh, entirely in this tab.
     No server, no upload.</p>

  <section class="card">
    <label for="file">splats <code>.npz</code> or Remi <code>.splat</code></label>
    <input id="file" type="file" accept=".npz,.splat,application/octet-stream">
    <div id="file-name" class="file-name">No file selected.</div>

    <div class="grid">
      <label>resolution
        <input id="resolution" type="number" min="16" max="1024" step="8" value="256"></label>
      <label>level (0–1)
        <input id="level" type="number" min="0.001" max="0.999" step="0.001" value="0.05"></label>
      <label>min component faces
        <input id="minfaces" type="number" min="0" step="50" value="500"></label>
      <label>target vertices (0 = off)
        <input id="target-vertices" type="number" min="0" max="1000000000" step="1" value="150000"></label>
      <label>taubin iterations
        <input id="taubin" type="number" min="0" step="1" value="2"></label>
      <label class="check"><input id="normalize" type="checkbox" checked>
        size normalise</label>
    </div>

    <button id="run" disabled>Convert to mesh</button>
    <div id="status">Initialising wasm…</div>
  </section>

  <section class="card" id="result" hidden>
    <div id="viewer" class="viewer-wrap">
      <button id="reset-view" class="viewer-reset" type="button">Reset view</button>
      <div class="viewer-hint">Drag to orbit · scroll to zoom · double-click to reset</div>
      <div id="viewer-error" class="viewer-error" hidden></div>
    </div>
    <pre id="report"></pre>
    <a id="download" href="#" download="mesh.ply">Download .ply</a>
  </section>

  <details>
    <summary>Notes</summary>
    <ul>
      <li>Everything runs locally; the splat file never leaves the page.</li>
      <li>Accepts Remi <code>REMIGAUS</code> <code>.splat</code> files and numeric <code>.npz</code> archives.</li>
      <li>The 3D preview uses an inlined Three.js build; no network is used.</li>
      <li>This wasm build is single-threaded. Start at 128–256³; 512³ is slow.</li>
      <li>A sphere shell works well at level ≈ 0.3; full scenes usually use ≈ 0.05.</li>
    </ul>
  </details>
</main>

<!-- Three.js r149 (MIT), vendored for offline use. -->
<script>
__THREE_JS__
</script>

<script>
__GLUE__
const WASM_BASE64 = "__WASM_BASE64__";

(function () {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const statusEl = $("status");
  const fileEl = $("file");
  const runEl = $("run");

  function setStatus(text, isError) {
    statusEl.textContent = text;
    statusEl.classList.toggle("error", !!isError);
  }
  function fmtBytes(n) {
    if (n < 1024) return n + " B";
    if (n < 1048576) return (n / 1024).toFixed(1) + " KiB";
    return (n / 1048576).toFixed(1) + " MiB";
  }
  function base64ToBytes(b64) {
    const binary = atob(b64);
    const bytes = new Uint8Array(binary.length);
    for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
    return bytes;
  }

  // ---------------------------------------------------------------- PLY I/O
  // The renderer writes a fixed binary little-endian PLY: x/y/z float32 per
  // vertex, then (uchar 3, int32 x3) per triangle.
  function parsePly(bytes) {
    const scan = new TextDecoder("ascii").decode(
      bytes.subarray(0, Math.min(bytes.length, 8192)));
    const marker = scan.indexOf("end_header\n");
    if (marker < 0) throw new Error("PLY header not found");
    const dataStart = marker + "end_header\n".length;
    const vertexMatch = /element vertex (\d+)/.exec(scan);
    const faceMatch = /element face (\d+)/.exec(scan);
    const nv = vertexMatch ? Number(vertexMatch[1]) : 0;
    const nf = faceMatch ? Number(faceMatch[1]) : 0;
    if (!nv || !nf) throw new Error("PLY contains no triangles");
    if (dataStart + nv * 12 + nf * 13 > bytes.length) {
      throw new Error("PLY payload is truncated");
    }

    const view = new DataView(bytes.buffer, bytes.byteOffset + dataStart);
    const positions = new Float32Array(nv * 3);
    for (let i = 0; i < positions.length; i++) {
      positions[i] = view.getFloat32(i * 4, true);
    }

    const faceView = new DataView(
      bytes.buffer, bytes.byteOffset + dataStart + nv * 12);
    const indices = new Uint32Array(nf * 3);
    let cursor = 0;
    for (let f = 0; f < nf; f++) {
      const count = faceView.getUint8(cursor);
      cursor += 1;
      if (count !== 3) throw new Error("Only triangle faces are supported");
      const a = faceView.getUint32(cursor, true);
      const b = faceView.getUint32(cursor + 4, true);
      const c = faceView.getUint32(cursor + 8, true);
      cursor += 12;
      if (a >= nv || b >= nv || c >= nv) {
        throw new Error("PLY face index out of range");
      }
      indices[f * 3] = a;
      indices[f * 3 + 1] = b;
      indices[f * 3 + 2] = c;
    }
    return { positions, indices, vertices: nv, triangles: nf };
  }

  // ------------------------------------------------------------ 3D preview
  let viewer = null;

  function initViewer() {
    if (viewer) return viewer;
    if (typeof THREE === "undefined") throw new Error("Three.js failed to load");
    const container = $("viewer");

    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    if ("outputEncoding" in renderer) renderer.outputEncoding = THREE.sRGBEncoding;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.05;
    renderer.domElement.style.display = "block";
    container.insertBefore(renderer.domElement, container.firstChild);

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(45, 1, 0.001, 1000);
    scene.add(new THREE.HemisphereLight(0xffffff, 0x2a3340, 0.55));
    const key = new THREE.DirectionalLight(0xffffff, 1.15);
    key.position.set(3, 5, 2);
    scene.add(key);
    const fill = new THREE.DirectionalLight(0x8fb4ff, 0.32);
    fill.position.set(-3, -1, -2);
    scene.add(fill);
    const rim = new THREE.DirectionalLight(0xffffff, 0.22);
    rim.position.set(0, -3, 4);
    scene.add(rim);

    const state = {
      renderer, scene, camera,
      mesh: null,
      target: new THREE.Vector3(),
      radius: 2,
      theta: 0.8,
      phi: 1.05,
      dragging: false,
      lastX: 0,
      lastY: 0,
      dirty: true,
    };

    function resize() {
      const width = container.clientWidth;
      const height = container.clientHeight;
      if (!width || !height) return;
      renderer.setSize(width, height, false);
      camera.aspect = width / height;
      camera.updateProjectionMatrix();
      state.dirty = true;
    }
    state.resize = resize;

    function applyCamera() {
      const { theta, phi, radius, target } = state;
      camera.position.set(
        target.x + radius * Math.sin(phi) * Math.sin(theta),
        target.y + radius * Math.cos(phi),
        target.z + radius * Math.sin(phi) * Math.cos(theta)
      );
      camera.lookAt(target);
      state.dirty = true;
    }

    function resetView() {
      state.theta = 0.8;
      state.phi = 1.05;
      if (state.mesh && state.mesh.geometry.boundingSphere) {
        const sphere = state.mesh.geometry.boundingSphere;
        const radius = Math.max(sphere.radius, 1e-5);
        state.target.copy(sphere.center);
        state.radius = radius * 2.35;
        camera.near = Math.max(radius * 0.001, 1e-6);
        camera.far = radius * 100;
        camera.updateProjectionMatrix();
      } else {
        state.target.set(0, 0, 0);
        state.radius = 2;
      }
      applyCamera();
    }
    state.resetView = resetView;

    container.addEventListener("pointerdown", (event) => {
      if (event.target.closest("button, .viewer-error")) return;
      state.dragging = true;
      state.lastX = event.clientX;
      state.lastY = event.clientY;
      try { container.setPointerCapture(event.pointerId); } catch (_) {}
      container.style.cursor = "grabbing";
    });
    container.addEventListener("pointermove", (event) => {
      if (!state.dragging) return;
      const dx = event.clientX - state.lastX;
      const dy = event.clientY - state.lastY;
      state.lastX = event.clientX;
      state.lastY = event.clientY;
      state.theta -= dx * 0.008;
      state.phi = Math.min(Math.PI - 0.05,
                           Math.max(0.05, state.phi - dy * 0.008));
      applyCamera();
    });
    function stopDrag(event) {
      state.dragging = false;
      container.style.cursor = "grab";
      try { container.releasePointerCapture(event.pointerId); } catch (_) {}
    }
    container.addEventListener("pointerup", stopDrag);
    container.addEventListener("pointercancel", stopDrag);
    container.addEventListener("wheel", (event) => {
      event.preventDefault();
      state.radius *= Math.exp(event.deltaY * 0.001);
      if (state.mesh && state.mesh.geometry.boundingSphere) {
        const radius = Math.max(state.mesh.geometry.boundingSphere.radius, 1e-5);
        state.radius = Math.min(radius * 8, Math.max(radius * 1.1, state.radius));
      }
      applyCamera();
    }, { passive: false });
    container.addEventListener("dblclick", resetView);
    $("reset-view").addEventListener("click", (event) => {
      event.stopPropagation();
      resetView();
    });

    if (typeof ResizeObserver !== "undefined") {
      new ResizeObserver(resize).observe(container);
    } else {
      window.addEventListener("resize", resize);
    }

    function loop() {
      if (state.dirty) {
        renderer.render(scene, camera);
        state.dirty = false;
      }
      requestAnimationFrame(loop);
    }

    viewer = state;
    resize();
    resetView();
    requestAnimationFrame(loop);
    return state;
  }

  function showMesh(parsed) {
    if (!parsed.vertices || !parsed.triangles) {
      throw new Error("mesh is empty");
    }
    const state = initViewer();

    if (state.mesh) {
      state.scene.remove(state.mesh);
      state.mesh.geometry.dispose();
      state.mesh.material.dispose();
    }

    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute(
      "position", new THREE.BufferAttribute(parsed.positions, 3));
    geometry.setIndex(new THREE.BufferAttribute(parsed.indices, 1));
    // Remi exports a Z-up frame; show it upright (Y-up) in Three.js.
    geometry.rotateX(-Math.PI / 2);
    geometry.computeVertexNormals();
    geometry.computeBoundingSphere();

    const material = new THREE.MeshStandardMaterial({
      color: 0x8fa3b8,
      roughness: 0.7,
      metalness: 0.04,
      side: THREE.DoubleSide,
    });
    const mesh = new THREE.Mesh(geometry, material);
    state.scene.add(mesh);
    state.mesh = mesh;
    state.resetView();
    state.dirty = true;
    return state;
  }

  // --------------------------------------------------------------- app
  try {
    wasm_bindgen.initSync({ module: new WebAssembly.Module(base64ToBytes(WASM_BASE64)) });
    $("version").textContent = "v" + wasm_bindgen.version();
    setStatus("Ready. Choose a .npz or .splat file.");
  } catch (err) {
    setStatus("Failed to initialise wasm: " + err, true);
    return;
  }

  fileEl.addEventListener("change", () => {
    const file = fileEl.files && fileEl.files[0];
    $("file-name").textContent = file
      ? file.name + " · " + fmtBytes(file.size)
      : "No file selected.";
    runEl.disabled = !file;
  });

  runEl.addEventListener("click", async () => {
    const file = fileEl.files && fileEl.files[0];
    if (!file) return;

    const resolution = clamp(Math.round(Number($("resolution").value) || 256), 16, 1024);
    const level = clamp(Number($("level").value) || 0.05, 0.001, 0.999);
    const minFaces = Math.max(0, Math.round(Number($("minfaces").value) || 0));
    const taubin = Math.max(0, Math.round(Number($("taubin").value) || 0));
    const target = clamp(Math.round(Number($("target-vertices").value) || 0), 0, 1000000000);
    const normalize = $("normalize").checked;

    function clamp(value, lo, hi) { return Math.min(hi, Math.max(lo, value)); }

    runEl.disabled = true;
    $("result").hidden = true;
    $("viewer-error").hidden = true;
    setStatus("Reading file…");
    await new Promise((resolve) => setTimeout(resolve, 20));

    try {
      const input = new Uint8Array(await file.arrayBuffer());
      setStatus("Converting at " + resolution + "³ … (single-threaded wasm; the tab will be busy)");
      await new Promise((resolve) => setTimeout(resolve, 30));

      const start = performance.now();
      const ply = wasm_bindgen.reconstruct_ply_with_vertex_budget(
        input, resolution, level, normalize, minFaces, taubin, target);
      const seconds = (performance.now() - start) / 1000;
      const parsed = parsePly(ply);

      const url = URL.createObjectURL(new Blob([ply], { type: "application/octet-stream" }));
      const link = $("download");
      if (link.dataset.url) URL.revokeObjectURL(link.dataset.url);
      link.dataset.url = url;
      link.href = url;
      link.download = file.name.replace(/\.(npz|splat)$/i, "") + ".ply";

      $("report").textContent = [
        "input       " + file.name + " (" + fmtBytes(input.length) + ")",
        "resolution  " + resolution + "³",
        "level       " + level,
        "output      " + parsed.vertices.toLocaleString() + " vertices, " +
                        parsed.triangles.toLocaleString() + " triangles (" +
                        fmtBytes(ply.length) + ")",
        ...(target && parsed.vertices > target
          ? ["target      " + target.toLocaleString() + " vertices not reached within the reduction limits"]
          : []),
        "time        " + seconds.toFixed(2) + " s",
      ].join("\n");
      $("result").hidden = false;

      try {
        const state = showMesh(parsed);
        requestAnimationFrame(() => { state.resize(); state.resetView(); });
      } catch (viewerError) {
        const errorEl = $("viewer-error");
        errorEl.textContent = "3D preview unavailable: " +
          (viewerError && viewerError.message ? viewerError.message : viewerError);
        errorEl.hidden = false;
      }
      setStatus("Done.");
    } catch (err) {
      setStatus("Conversion failed: " + (err && err.message ? err.message : err), true);
    } finally {
      runEl.disabled = false;
    }
  });

  // Small debug/test surface for automated checks.
  globalThis.__splatmesh = { parsePly, showMesh };
})();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
