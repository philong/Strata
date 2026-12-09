"""Pictures for a .strata tier on the standalone host (strata-q4-lite --vision Vision.strata) are gated on the INSTALLED engine's version (qwen4_family.ENGINE_FEATURE_MIN["vision"]).
The released engines (0.1.74 and older) exit 2 on `--vision`: they get no flag, no Vision file in the plan and no picture row; the same Control switches pictures on when the feed delivers
an engine >= 0.1.75.  The GGUF build (UD) and a Mac tier (Metal converter) are not affected."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from strata_control import qwen4_family as q4  # noqa: E402

RELEASED = ("0.1.74", "0.1.74.1", "0.1.73", None)
NEW = q4.ENGINE_FEATURE_MIN["vision"]

# ---- the 0.2.33 AMD route table (LITE-OUT, 0.2.34): a .strata tier on hip ran on the standalone strata-q4-lite.  No route reaches that host since 0.2.34 (owner 2026-12-16: one engine on AMD
# too); the cases below pin the host's own behaviour, which a saved config that is not moved yet can still reach, so the module runs with the old table put back.
_Q4LITE_LEGACY: list = []


def setUpModule():
    from unittest import mock as _mock
    from strata_control import qwen4_family as _F
    _Q4LITE_LEGACY[:] = [_mock.patch.object(_F, "Q4LITE_BACKENDS", ("hip",)),
                         _mock.patch.dict(_F.PROGRAM_BY_SOURCE_BACKEND, {("strata", "hip"): _F.STRATA_PROGRAM}),
                         _mock.patch.dict(_F.PACKAGE_PROGRAMS, {"hip": (_F.GGUF_PROGRAM, _F.STRATA_PROGRAM)}),
                         _mock.patch.object(_F, "main_route_default", lambda build=None, backend=None, **kw: build in _F.BUILDS and str(backend or "cuda").strip().lower() in ("cuda", "sycl"))]
    for p in _Q4LITE_LEGACY:
        p.start()


def tearDownModule():
    for p in reversed(_Q4LITE_LEGACY):
        p.stop()
    _Q4LITE_LEGACY.clear()


class on_engine:
    """The installed engine's version, with no local `--build` engine here (a developer's own build would otherwise answer for it)."""
    def __init__(self, version):
        self.patches = (mock.patch.object(q4, "installed_engine_version", lambda components=None: version),
                        mock.patch.object(q4, "local_engine_exe", lambda home=None: None))

    def __enter__(self):
        for p in self.patches:
            p.start()

    def __exit__(self, *exc):
        for p in self.patches:
            p.stop()


class VisionGate(unittest.TestCase):
    def test_the_threshold_is_the_new_engine(self):
        self.assertEqual(NEW, "0.1.75")
        self.assertFalse(q4.STRATA_BUILD_FLAG_READY["vision"], "the table stays False: the installed engine decides")

    def test_released_engine_reads_no_pictures_and_gets_no_flag(self):
        for version in RELEASED:
            with on_engine(version):
                self.assertFalse(q4.strata_vision_ready(), version)
                for build in q4.BUILDS:
                    self.assertFalse(q4.vision_ready(build, "hip"), (version, build))          # AMD: the standalone host (one engine, owner 2026-12-14: the only backend that still has it)
                    self.assertTrue(q4.vision_ready(build, "cuda"), (version, build))          # NVIDIA: the main route reads pictures with strata-vision, whatever the old engine says
                args = q4.engine_args("/m/Compact.strata", ple="/m/ple.gguf", vision="/m/Vision.strata", ctx=32768, backend="hip")
                self.assertNotIn("--vision", args, version)

    def test_new_engine_reads_pictures_and_the_flag_comes_with_the_model(self):
        for version in (NEW, "0.1.75.1", "0.1.76"):
            with on_engine(version):
                self.assertTrue(q4.strata_vision_ready(), version)
                for build in q4.BUILDS:
                    self.assertTrue(q4.vision_ready(build), (version, build))
                args = q4.engine_args("/m/Compact.strata", ple="/m/ple.gguf", vision="/m/Vision.strata", ctx=32768)
                self.assertEqual(args[args.index("--vision") + 1], "/m/Vision.strata", version)
                self.assertNotIn("--vision", q4.engine_args("/m/Compact.strata", ple="/m/ple.gguf", ctx=32768), "no picture file: no flag")

    def test_the_gguf_build_and_a_mac_tier_do_not_depend_on_it(self):
        for version in RELEASED + (NEW,):
            with on_engine(version):
                self.assertTrue(q4.vision_ready("UD-Q4_K_XL"), version)
                self.assertTrue(q4.vision_ready("Compact", "metal"), version)         # the Metal converter path: pictures since 0.2.26


@unittest.skipIf(sys.platform == "win32", "the stand-in engine is a shell script")
class LocalBuild(unittest.TestCase):
    """`setup --build` compiles strata-q4-lite into <home>/engine-q4_lite (BUILD.json source "local"): not an installed component, so its own `--features` line decides."""

    def make(self, home: Path, line: str, source: str = "local") -> None:
        import json
        d = home / f"engine-{q4.SHAPE}"
        d.mkdir(parents=True)
        (d / "BUILD.json").write_text(json.dumps({"version": "local", "source": source, "shape": q4.SHAPE}), encoding="utf-8")
        exe = d / q4.STRATA_EXE
        exe.write_text(f"#!/bin/sh\necho '{line}'\n", encoding="utf-8")
        exe.chmod(0o755)

    def ready(self, home: Path) -> bool:
        with mock.patch.object(q4, "installed_engine_version", lambda components=None: None), \
             mock.patch.dict("os.environ", {"STRATA_INSTALL_DIR": str(home)}):
            return q4.strata_vision_ready() and all(q4.vision_ready(b, "hip") for b in q4.BUILDS)

    def test_a_local_engine_that_reads_pictures(self):
        import tempfile
        with tempfile.TemporaryDirectory() as t:
            self.make(Path(t), "features vision=1 mtp=1 version=0.1.78")
            self.assertTrue(self.ready(Path(t)))

    def test_a_local_engine_without_pictures_and_no_local_engine(self):
        import tempfile
        with tempfile.TemporaryDirectory() as t:
            self.make(Path(t), "features vision=0 mtp=1")
            self.assertFalse(self.ready(Path(t)))
        with tempfile.TemporaryDirectory() as t:
            self.assertFalse(self.ready(Path(t)))
        with tempfile.TemporaryDirectory() as t:                                    # an engine fetched from the feed, not compiled here: its version decides, not this probe
            self.make(Path(t), "features vision=1", source="feed")
            self.assertFalse(self.ready(Path(t)))


if __name__ == "__main__":
    unittest.main()
