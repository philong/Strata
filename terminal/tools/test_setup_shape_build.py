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
    def build(self, shape, gpu, *, hip=False, cards=(), nvcc=NVCC, geometry="q4_lite"):
        """build_shape_engine with the commands recorded instead of run; returns (the CMake configure command, the install_build_tools mock)."""
        tools = mock.Mock(return_value=(nvcc, None))
        cmds = []
        with tempfile.TemporaryDirectory() as tmp:
            src, home = Path(tmp) / "engine", Path(tmp) / "terminal"
            src.mkdir()
            home.mkdir()
            (src / "CMakeLists.txt").write_text("", encoding="utf-8")

            def fake_run(cmd, *args, **kw):
                cmds.append([str(c) for c in cmd])
                if "--build" in cmd:                   # the compile: leave the executable where the build puts it
                    if shape == setup.qwen4_family.SHAPE:
                        exe = src / f"build-{shape}-gguf" / setup.qwen4_family.EXE
                    elif shape == shape_engine.NEMOCHONK_SHAPE and not hip:
                        exe = src / f"build-{shape}" / ("ncx.exe" if setup.WIN else "ncx")
                    else:
                        exe = src / f"build-{shape}" / shape_engine.exe_name(shape)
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
                out = setup.build_shape_engine(shape, gpu, hip, 13, True)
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

    def test_qwen4_compiles_strata_for_the_q4_lite_geometry(self):
        """Qwen4-35B-A3B runs every build on `strata` at -DSTRATA_GEOMETRY=q4_lite: no package holds strata-q4-lite since 0.2.34, and it cannot read a GGUF build ("unknown option --pack")."""
        cfg, _ = self.build(setup.qwen4_family.SHAPE, {"arch": "gfx1150:sramecc-:xnack-"}, hip=True)
        self.assertFalse(cfg[cfg.index("-S") + 1].endswith("q4lite"))
        self.assertTrue(cfg[cfg.index("-B") + 1].endswith("build-q4_lite-gguf"))
        for d in ("-DSTRATA_GEOMETRY=q4_lite", "-DSTRATA_ENABLE_HIP=ON", "-DSTRATA_ENABLE_CUDA=OFF", "-DCMAKE_HIP_ARCHITECTURES=gfx1150",
                  "-DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++", "-DCMAKE_HIP_COMPILER_ROCM_ROOT=/opt/rocm"):
            self.assertIn(d, cfg)
        self.assertFalse([d for d in cfg if d.startswith("-DQ4LITE") or "STRATA_GGUF_MAIN_DISABLED" in d])
        self.assertEqual((self.meta["entrypoint"], self.meta["lib_dirs"]), ("strata", ["/opt/rocm/lib"]))

    def test_qwen4_on_nvidia_compiles_strata_for_the_cards_in_the_pc(self):
        cfg, _ = self.build(setup.qwen4_family.SHAPE, {"arch": 86, "archs": [86]}, cards=[card(0, 86)])
        for d in ("-DSTRATA_GEOMETRY=q4_lite", "-DSTRATA_ENABLE_CUDA=ON", "-DSTRATA_ENABLE_HIP=OFF", "-DCMAKE_CUDA_ARCHITECTURES=86", f"-DCMAKE_CUDA_COMPILER={NVCC}"):
            self.assertIn(d, cfg)
        self.assertFalse([d for d in cfg if d.startswith("-DQ4LITE")])
        self.assertEqual((self.meta["entrypoint"], self.meta["backend"]), ("strata", "cuda"))

    def test_qwen4_build_of_another_geometry_stops(self):
        with self.assertRaises(SystemExit):
            self.build(setup.qwen4_family.SHAPE, {"arch": "gfx1150"}, hip=True, geometry="flash_next")

    def test_qwen4_is_not_compiled_on_a_mac(self):
        """A Mac runs Qwen4 on `strata` from the feed's Metal engine: --build leaves it to the download, as before."""
        with mock.patch.object(setup.sys, "platform", "darwin"):
            self.assertIsNone(setup.build_shape_engine(setup.qwen4_family.SHAPE, {"arch": "metal"}, False, None, True))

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
    """setup --build on Qwen4: the run config's exe is `strata`, the program every build runs on (a GGUF build once wrote strata-q4-lite and stopped at "unknown option --pack")."""

    def test_every_build_runs_on_strata(self):
        F = setup.qwen4_family
        with tempfile.TemporaryDirectory() as tmp:
            eng = Path(tmp)
            (eng / "BUILD.json").write_text('{"source": "local", "lib_dirs": ["/opt/rocm/lib"]}', encoding="utf-8")
            setup.SHAPE_ENGINE.clear()
            setup.SHAPE_ENGINE.update({"shape": F.SHAPE})
            a = mock.Mock(build=True, yes=True, vision_mode=None, vision="no")
            try:
                with mock.patch.object(setup, "CONTROL", False), mock.patch.object(setup, "llama_cpp_if_here", return_value=None), \
                        mock.patch.object(setup.sys, "platform", "linux"), \
                        mock.patch.object(setup, "build_shape_engine", return_value=eng):
                    _, _, _, lib_dirs, _, _ = setup.shape_engine_step(a, {"arch": "gfx1150"}, "none", hip=True)
                    self.assertEqual(Path(setup.engine_exe(eng)).name, F.EXE)
                    self.assertEqual(lib_dirs, ["/opt/rocm/lib"])
            finally:
                setup.SHAPE_ENGINE.clear()


    def test_nemochonk_build_uses_local_exe_and_hip_lib_dirs(self):
        with tempfile.TemporaryDirectory() as tmp:
            eng = Path(tmp)
            (eng / "BUILD.json").write_text('{"source": "local", "lib_dirs": ["/opt/rocm/lib"]}', encoding="utf-8")
            setup.SHAPE_ENGINE.clear()
            setup.SHAPE_ENGINE["shape"] = shape_engine.NEMOCHONK_SHAPE
            a = mock.Mock(build=True, yes=True, vision_mode=None, vision="no")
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


class Qwen4PictureReader(unittest.TestCase):
    """setup --build on Qwen4: the picture reader goes beside the local `strata` only when pictures are asked; on AMD the HIP reader too (for "gpu")."""

    def reader(self, vision, gpu, *, hip):
        with tempfile.TemporaryDirectory() as tmp:
            eng = Path(tmp)
            (eng / "BUILD.json").write_text('{"source": "local", "entrypoint": "strata"}', encoding="utf-8")
            with mock.patch.object(setup, "build_vision_hip") as vhip, mock.patch.object(setup, "build_vision_cpu") as vcpu:
                got = setup.q4_build_vision_reader(mock.Mock(vision_mode=None, vision=vision), eng, gpu, hip)
            return got, vhip, vcpu

    def test_pictures_off_compiles_no_reader(self):
        for hip in (True, False):
            got, vhip, vcpu = self.reader("no", {"arch": "gfx1150", "vram_gb": 16.0}, hip=hip)
            self.assertEqual(got, "none")
            vhip.assert_not_called()
            vcpu.assert_not_called()

    def test_amd_gpu_gets_the_hip_reader_for_the_card(self):
        got, vhip, vcpu = self.reader("gpu", {"arch": "gfx1150:sramecc-:xnack-", "vram_gb": 16.0}, hip=True)
        self.assertEqual(got, "gpu")
        self.assertEqual((vhip.call_args.args[5], vhip.call_args.args[6]), (["gfx1150"], "gpu"))
        vcpu.assert_not_called()                                   # build_vision_hip compiles the CPU reader itself (the fallback)

    def test_amd_cpu_gets_only_the_cpu_reader(self):
        got, vhip, _ = self.reader("cpu", {"arch": "gfx1150", "vram_gb": 16.0}, hip=True)
        self.assertEqual((got, vhip.call_args.args[6]), ("cpu", "cpu"))

    def test_nvidia_gets_the_cpu_reader(self):
        got, vhip, vcpu = self.reader("cpu", {"arch": 86, "vram_gb": 24.0}, hip=False)
        self.assertEqual(got, "cpu")
        vhip.assert_not_called()
        vcpu.assert_called_once()

    def test_the_hip_reader_built_here_is_the_one_setup_picks(self):
        """build_vision_hip's BUILD.json is what vision_reader.choose reads: the folder answers "gpu" for the card it was built for."""
        from strata_control import vision_reader
        with tempfile.TemporaryDirectory() as tmp:
            root, eng = Path(tmp), Path(tmp) / "engine-q4_lite"
            eng.mkdir()
            (eng / "BUILD.json").write_text('{"source": "local", "entrypoint": "strata"}', encoding="utf-8")

            def fake_cmake(vsrc, bdir, target, defs, *rest):
                (Path(bdir) / "bin").mkdir(parents=True, exist_ok=True)
                for name in (setup.VEXE, setup.HVEXE):
                    (Path(bdir) / "bin" / name).write_text("", encoding="utf-8")
            with mock.patch.object(setup, "ROOT", root), mock.patch.object(setup, "cmake_build", side_effect=fake_cmake), \
                    mock.patch.object(setup, "rocm_root", return_value=(Path("/opt/rocm"), ["/opt/rocm/lib"])), \
                    mock.patch.object(setup, "rocm_clang", return_value=Path("/opt/rocm/llvm/bin/clang++")), \
                    mock.patch.object(setup, "hip_host_compiler_defs", return_value=[]), \
                    mock.patch.dict(setup.os.environ, {"ROCM_PATH": "/opt/rocm"}), contextlib.redirect_stdout(io.StringIO()):
                setup.q4_build_vision_reader(mock.Mock(vision_mode=None, vision="gpu"), eng, {"arch": "gfx1150", "vram_gb": 16.0}, True)
            self.assertTrue((eng / setup.VEXE).is_file() and (eng / setup.HVEXE).is_file())
            r = vision_reader.choose(eng, "gpu", windows=False, gpu_arch="gfx1150", archs=setup.reader_archs(eng))
            self.assertEqual(r.mode, "gpu")
            self.assertEqual(Path(r.exe).name, setup.HVEXE)

    def test_the_step_asks_for_it_only_for_qwen4(self):
        with tempfile.TemporaryDirectory() as tmp:
            eng = Path(tmp)
            (eng / "BUILD.json").write_text('{"source": "local"}', encoding="utf-8")
            for shape, called in ((setup.qwen4_family.SHAPE, True), (shape_engine.INKLING_SHAPE, False)):
                setup.SHAPE_ENGINE.clear()
                setup.SHAPE_ENGINE["shape"] = shape
                try:
                    with mock.patch.object(setup, "CONTROL", False), mock.patch.object(setup, "llama_cpp_if_here", return_value=None), \
                            mock.patch.object(setup.sys, "platform", "linux"), mock.patch.object(setup, "build_shape_engine", return_value=eng), \
                            mock.patch.object(setup, "q4_build_vision_reader") as reader:
                        setup.shape_engine_step(mock.Mock(build=True, yes=True), {"arch": "gfx1150"}, "none", hip=True)
                    self.assertEqual(reader.called, called, shape)
                finally:
                    setup.SHAPE_ENGINE.clear()


if __name__ == "__main__":
    unittest.main()
