"""#6952: a shape engine compiled with --build (strata-inkling, strata-hy4) gets code for the cards in the PC, like the Strata engine.
Its CMake step had no CMAKE_CUDA_ARCHITECTURES, so engine/cmake/backends/cuda.cmake built it for sm_120 only, and on an RTX 3090
strata-inkling launched no kernel and answered "!!!!" at ~1,000 tok/s.

    python -m unittest tools.test_setup_shape_build
"""
from __future__ import annotations

import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import setup  # noqa: E402
from strata_control import shape_engine  # noqa: E402

NVCC = "/usr/local/cuda-13.1/bin/nvcc"


def card(index, arch, vram=24.0):
    return {"index": index, "arch": arch, "vram_gb": vram, "name": f"card{index}"}


class ShapeEngineBuild(unittest.TestCase):
    def build(self, shape, gpu, *, hip=False, cards=(), nvcc=NVCC, program=None, geometry="q4_lite", home_files=None):
        """build_shape_engine with the commands recorded instead of run; returns (the CMake configure command, the install_build_tools mock)."""
        tools = mock.Mock(return_value=(nvcc, None))
        cmds = []
        with tempfile.TemporaryDirectory() as tmp:
            src, home = Path(tmp) / "engine", Path(tmp) / "terminal"
            src.mkdir()
            home.mkdir()
            for rel, text in (home_files or {}).items():         # what an earlier --build left in <home>
                (home / rel).parent.mkdir(parents=True, exist_ok=True)
                (home / rel).write_text(text, encoding="utf-8")
            (src / "CMakeLists.txt").write_text("", encoding="utf-8")

            def fake_run(cmd, *args, **kw):
                cmds.append([str(c) for c in cmd])
                if "--build" in cmd:                   # the compile: leave the executable where the build puts it
                    if program == setup.qwen4_family.GGUF_PROGRAM:
                        exe = src / f"build-{shape}-gguf" / setup.qwen4_family.EXE
                    elif shape == shape_engine.NEMOCHONK_SHAPE and not hip:
                        exe = src / f"build-{shape}" / ("ncx.exe" if setup.WIN else "ncx")
                    else:
                        exe = src / f"build-{shape}" / (setup.qwen4_family.STRATA_EXE if shape == setup.qwen4_family.SHAPE else shape_engine.exe_name(shape))
                    exe.parent.mkdir(parents=True, exist_ok=True)
                    exe.write_text("built-ncx", encoding="utf-8")

            with mock.patch.object(setup, "engine_src", return_value=src), \
                    mock.patch.object(setup, "home", return_value=home), \
                    mock.patch.object(setup, "run", side_effect=fake_run), \
                    mock.patch.object(setup, "gpus", return_value=list(cards)), \
                    mock.patch.object(setup, "install_build_tools", tools), \
                    mock.patch.object(setup.shutil, "which", side_effect=lambda name: f"/usr/bin/{name}"), \
                    mock.patch.object(setup.sys, "platform", "linux"), \
                    mock.patch.object(setup, "rocm_root", return_value=(Path("/opt/rocm"), ["/opt/rocm/lib"])), \
                    mock.patch.object(setup, "rocm_clang", return_value=Path("/opt/rocm/llvm/bin/clang++")), \
                    mock.patch.object(setup.subprocess, "run", return_value=mock.Mock(stdout=f"{geometry}\n", returncode=0)), \
                    mock.patch.dict(setup.os.environ, {}), \
                    contextlib.redirect_stdout(io.StringIO()):
                out = setup.build_shape_engine(shape, gpu, hip, 13, True, program=program)
                self.cmds = cmds
                self.meta = __import__("json").loads((out / "BUILD.json").read_text(encoding="utf-8"))
        return cmds[0], tools

    def test_nemochonk_hip_is_built_from_its_hip_project(self):
        cfg, tools = self.build(shape_engine.NEMOCHONK_SHAPE, {"arch": "gfx1201:sramecc-:xnack-"}, hip=True)
        self.assertTrue(cfg[cfg.index("-S") + 1].endswith(str(Path("src") / "nemochonk" / "hip")))
        for d in ("-DNC_HIP_ARCH=gfx1201", "-DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++", "-DCMAKE_HIP_COMPILER_ROCM_ROOT=/opt/rocm"):
            self.assertIn(d, cfg)
        self.assertIn("ncx", self.cmds[1])
        self.assertEqual((self.meta["entrypoint"], self.meta["backend"], self.meta["lib_dirs"]), ("strata-nemochonk", "hip", ["/opt/rocm/lib"]))
        tools.assert_not_called()

    def test_nemochonk_cuda_builds_ncx_for_the_cards(self):
        cfg, _ = self.build(shape_engine.NEMOCHONK_SHAPE, {"arch": 86, "archs": [86]}, cards=[card(0, 86)])
        self.assertTrue(cfg[cfg.index("-S") + 1].endswith(str(Path("src") / "nemochonk")))
        self.assertIn("-DCMAKE_CUDA_ARCHITECTURES=86", cfg)
        self.assertIn(f"-DCMAKE_CUDA_COMPILER={NVCC}", cfg)
        self.assertIn("ncx", self.cmds[1])
        self.assertEqual((self.meta["entrypoint"], self.meta["backend"]), ("strata-nemochonk", "cuda"))

    def test_qwen4_q4_lite_is_built_from_its_own_project_for_the_amd_igpu(self):
        cfg, _ = self.build(setup.qwen4_family.SHAPE, {"arch": "gfx1150:sramecc-:xnack-"}, hip=True)
        self.assertTrue(cfg[cfg.index("-S") + 1].endswith(str(Path("src") / "q4lite")))
        for d in ("-DQ4LITE_HIP=ON", "-DQ4LITE_HIP_ARCH=gfx1150", "-DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++", "-DCMAKE_HIP_COMPILER_ROCM_ROOT=/opt/rocm",
                  "-DCMAKE_CXX_FLAGS=-DSTRATA_GGUF_MAIN_DISABLED=1"):
            self.assertIn(d, cfg)
        self.assertNotIn("-DSTRATA_ENABLE_HIP=ON", cfg)
        self.assertEqual((self.meta["entrypoint"], self.meta["backend"], self.meta["lib_dirs"]), ("strata-q4-lite", "hip", ["/opt/rocm/lib"]))

    def test_qwen4_gguf_build_compiles_strata_for_the_q4_lite_geometry(self):
        """A Qwen4 GGUF build runs on `strata` at -DSTRATA_GEOMETRY=q4_lite: strata-q4-lite stops at its first flag ("unknown option --pack", exit 2)."""
        cfg, _ = self.build(setup.qwen4_family.SHAPE, {"arch": "gfx1150:sramecc-:xnack-"}, hip=True, program=setup.qwen4_family.GGUF_PROGRAM)
        self.assertFalse(cfg[cfg.index("-S") + 1].endswith("q4lite"))
        self.assertTrue(cfg[cfg.index("-B") + 1].endswith("build-q4_lite-gguf"))
        for d in ("-DSTRATA_GEOMETRY=q4_lite", "-DSTRATA_ENABLE_HIP=ON", "-DSTRATA_ENABLE_CUDA=OFF", "-DCMAKE_HIP_ARCHITECTURES=gfx1150",
                  "-DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++", "-DCMAKE_HIP_COMPILER_ROCM_ROOT=/opt/rocm"):
            self.assertIn(d, cfg)
        self.assertFalse([d for d in cfg if d.startswith("-DQ4LITE") or "STRATA_GGUF_MAIN_DISABLED" in d])
        self.assertEqual((self.meta["entrypoint"], self.meta["programs"], self.meta["lib_dirs"]), ("strata", ["strata"], ["/opt/rocm/lib"]))

    def test_qwen4_gguf_build_keeps_the_strata_q4_lite_already_there(self):
        before = {"engine-q4_lite/strata-q4-lite": "", "engine-q4_lite/BUILD.json": '{"source": "local", "entrypoint": "strata-q4-lite"}'}
        self.build(setup.qwen4_family.SHAPE, {"arch": "gfx1150"}, hip=True, program=setup.qwen4_family.GGUF_PROGRAM, home_files=before)
        self.assertEqual(self.meta["programs"], ["strata", "strata-q4-lite"])

    def test_qwen4_gguf_build_of_another_geometry_stops(self):
        with self.assertRaises(SystemExit):
            self.build(setup.qwen4_family.SHAPE, {"arch": "gfx1150"}, hip=True, program=setup.qwen4_family.GGUF_PROGRAM, geometry="flash_next")

    def test_qwen4_q4_lite_on_nvidia_gets_the_cards_archs(self):
        cfg, _ = self.build(setup.qwen4_family.SHAPE, {"arch": 86, "archs": [86]}, cards=[card(0, 86)])
        self.assertIn("-DQ4LITE_CUDA_ARCH=86", cfg)
        self.assertIn(f"-DCMAKE_CUDA_COMPILER={NVCC}", cfg)
        self.assertNotIn("-DQ4LITE_HIP=ON", cfg)

    def test_inkling_is_built_for_the_card_in_the_pc(self):
        cfg, tools = self.build(shape_engine.INKLING_SHAPE, {"arch": 86, "archs": [86]}, cards=[card(0, 86)])
        self.assertIn("-DCMAKE_CUDA_ARCHITECTURES=86", cfg)
        self.assertIn(f"-DCMAKE_CUDA_COMPILER={NVCC}", cfg)
        self.assertEqual(tools.call_args.args[0]["archs"], [86])
        self.assertEqual(tools.call_args.args[0]["toolkit"], 13)

    def test_hy4_is_built_for_the_card_in_the_pc(self):
        cfg, _ = self.build(shape_engine.HY4_SHAPE, {"arch": 89, "archs": [89]}, cards=[card(0, 89)])
        self.assertIn("-DCMAKE_CUDA_ARCHITECTURES=89", cfg)
        self.assertIn(f"-DCMAKE_CUDA_COMPILER={NVCC}", cfg)

    def test_every_usable_card_in_the_pc_gets_code(self):
        cfg, _ = self.build(shape_engine.INKLING_SHAPE, {"arch": 86, "archs": [86]}, cards=[card(0, 86), card(1, 120, 32.0)])
        self.assertIn("-DCMAKE_CUDA_ARCHITECTURES=86;120", cfg)

    def test_windows_paths_get_forward_slashes(self):
        """#5694: CMake stops on a back-slashed CMAKE_CUDA_COMPILER, and this configure does not go through cmake_build."""
        nvcc = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1\bin\nvcc.exe"
        with mock.patch.object(setup, "WIN", True):
            cfg, _ = self.build(shape_engine.INKLING_SHAPE, {"arch": 86, "archs": [86]}, cards=[card(0, 86)], nvcc=nvcc)
        self.assertIn("-DCMAKE_CUDA_COMPILER=C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.1/bin/nvcc.exe", cfg)

    def test_hip_gets_no_cuda_options(self):
        for shape in (shape_engine.INKLING_SHAPE, shape_engine.HY4_SHAPE):
            cfg, tools = self.build(shape, {"arch": 86, "archs": [86]}, hip=True)
            self.assertFalse([d for d in cfg if d.startswith("-DCMAKE_CUDA")], shape)
            tools.assert_not_called()


class Qwen4BuildProgram(unittest.TestCase):
    """setup --build on Qwen4: the run config's exe is the program the model's source runs on (a GGUF build wrote strata-q4-lite and stopped at "unknown option --pack")."""

    def step(self, program):
        F = setup.qwen4_family
        with tempfile.TemporaryDirectory() as tmp:
            eng = Path(tmp)
            (eng / "BUILD.json").write_text('{"source": "local", "lib_dirs": ["/opt/rocm/lib"]}', encoding="utf-8")
            setup.SHAPE_ENGINE.clear()
            setup.SHAPE_ENGINE.update({"shape": F.SHAPE, **({"program": program} if program else {})})
            a = mock.Mock(build=True, yes=True)
            try:
                with mock.patch.object(setup, "CONTROL", False), mock.patch.object(setup, "llama_cpp_if_here", return_value=None), \
                        mock.patch.object(setup.sys, "platform", "linux"), \
                        mock.patch.object(setup, "build_shape_engine", return_value=eng) as built:
                    setup.shape_engine_step(a, {"arch": "gfx1150"}, "none", hip=True)
                    return built.call_args.kwargs["program"], Path(setup.engine_exe(eng)).name
            finally:
                setup.SHAPE_ENGINE.clear()

    def test_gguf_build_runs_on_strata(self):
        self.assertEqual(self.step(None), (setup.qwen4_family.GGUF_PROGRAM, setup.qwen4_family.EXE))

    def test_strata_build_runs_on_strata_q4_lite(self):
        F = setup.qwen4_family
        self.assertEqual(self.step(F.STRATA_PROGRAM), (F.STRATA_PROGRAM, F.STRATA_EXE))

    def test_nemochonk_build_uses_local_exe_and_hip_lib_dirs(self):
        with tempfile.TemporaryDirectory() as tmp:
            eng = Path(tmp)
            (eng / "BUILD.json").write_text('{"source": "local", "lib_dirs": ["/opt/rocm/lib"]}', encoding="utf-8")
            setup.SHAPE_ENGINE.clear()
            setup.SHAPE_ENGINE["shape"] = shape_engine.NEMOCHONK_SHAPE
            a = mock.Mock(build=True, yes=True)
            try:
                with mock.patch.object(setup, "CONTROL", False), mock.patch.object(setup, "llama_cpp_if_here", return_value=None), \
                        mock.patch.object(setup.sys, "platform", "linux"), \
                        mock.patch.object(setup, "build_shape_engine", return_value=eng) as built:
                    _, out_eng, _, lib_dirs, _, _ = setup.shape_engine_step(a, {"arch": "gfx1201"}, "none", hip=True)
                    self.assertEqual(built.call_args.args[0], shape_engine.NEMOCHONK_SHAPE)
                    self.assertEqual(Path(setup.engine_exe(out_eng)).name, shape_engine.exe_name(shape_engine.NEMOCHONK_SHAPE))
                    self.assertEqual(lib_dirs, ["/opt/rocm/lib"])
            finally:
                setup.SHAPE_ENGINE.clear()


if __name__ == "__main__":
    unittest.main()
