"""Keep X4 dependencies isolated and reuse an existing Metal executable."""

import os
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


class InstallerTests(unittest.TestCase):
    def test_lock_has_only_pinned_public_apple_silicon_dependencies(self):
        entries = (SCRIPTS / "colmap-metal-osx-arm64.lock").read_text().splitlines()
        data = [line for line in entries if line and not line.startswith("#")]
        self.assertEqual(data[0], "@EXPLICIT")
        packages = set()
        for line in data[1:]:
            self.assertRegex(
                line,
                r"^https://conda\.anaconda\.org/conda-forge/(osx-arm64|noarch)/"
                r"[0-9A-Za-z_+.%\-]+\.(conda|tar\.bz2)#[0-9a-f]{64}$",
            )
            name = line.rsplit("/", 1)[-1].rsplit("-", 2)[0]
            self.assertNotIn(name, packages)
            packages.add(name)
        self.assertTrue(
            {"ceres-solver", "libfaiss", "eigen", "ninja", "glew", "llvm-openmp"}
            <= packages
        )

    def test_custom_mapper_is_checked_before_any_installation(self):
        with TemporaryDirectory() as folder:
            executable = Path(folder) / "my mapper"
            for mode in ("Metal", "CUDA"):
                executable.write_text(
                    f"""#!/bin/sh
case "$*" in
  -h) echo "COLMAP (test with {mode})" ;;
  'global_mapper -h'|'rig_configurator -h') exit 0 ;;
  *) exit 1 ;;
esac
"""
                )
                executable.chmod(0o700)
                result = subprocess.run(
                    ["bash", SCRIPTS / "setup_colmap_metal.sh"],
                    capture_output=True,
                    check=False,
                    env={**os.environ, "SCENE_COLMAP_METAL": str(executable)},
                    text=True,
                )
                self.assertEqual(result.returncode == 0, mode == "Metal", result.stderr)
                if mode != "Metal":
                    self.assertIn("SCENE_COLMAP_METAL", result.stderr)

    def test_setup_help_and_invalid_options_do_not_install(self):
        for arg, code in [("--help", 0), ("--unknown", 2)]:
            result = subprocess.run(
                ["bash", SCRIPTS / "setup_mlx.sh", arg],
                capture_output=True,
                check=False,
                text=True,
            )
            self.assertEqual(result.returncode, code)
            self.assertIn("--x4", result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
