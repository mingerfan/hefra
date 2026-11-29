"""Inspect editable-package metadata without invoking a package manager."""

from pathlib import Path
import tomllib
import unittest

import hefra


class ProjectMetadataTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(hefra.__file__).resolve().parents[2]
        self.metadata = tomllib.loads((self.root / "pyproject.toml").read_text(encoding="utf-8"))

    def test_hatchling_backend_and_declared_python_jinja_requirements(self):
        self.assertEqual(self.metadata["build-system"], {
            "requires": ["hatchling>=1.27,<2"], "build-backend": "hatchling.build",
        })
        project = self.metadata["project"]
        self.assertEqual(project["name"], "hefra")
        self.assertEqual(project["requires-python"], ">=3.12")
        self.assertEqual(project["dependencies"], ["Jinja2>=3.1.6,<4"])

    def test_version_is_dynamic_from_the_lazy_python_package(self):
        self.assertEqual(self.metadata["project"]["dynamic"], ["version"])
        self.assertNotIn("version", self.metadata["project"])
        version_path = self.metadata["tool"]["hatch"]["version"]["path"]
        self.assertEqual((self.root / version_path).resolve(), Path(hefra.__file__).resolve())
        self.assertEqual(hefra.__version__, "0.3.0")

    def test_console_script_and_wheel_include_source_package_resources(self):
        self.assertEqual(self.metadata["project"]["scripts"], {"hefra": "hefra.__main__:main"})
        packages = self.metadata["tool"]["hatch"]["build"]["targets"]["wheel"]["packages"]
        self.assertEqual(packages, ["python/hefra"])
        package = self.root / packages[0]
        for resource in ("component_spec.py", "components/__init__.py", "generate.py",
                         "templates/components.cmake.j2", "templates/registrations.h.j2"):
            with self.subTest(resource=resource):
                self.assertTrue((package / resource).is_file())
        self.assertFalse((package / "components.json").exists())
        self.assertFalse((package / "components.py").exists())

    def test_source_distribution_keeps_native_checkout_inputs(self):
        include = self.metadata["tool"]["hatch"]["build"]["targets"]["sdist"]["include"]
        for path in ("/python", "/cmake", "/src", "/examples", "/tests",
                     "/CMakeLists.txt", "/CMakePresets.json", "/pyproject.toml"):
            with self.subTest(path=path):
                self.assertIn(path, include)
        for path in ("/llvm-version.json", "/scripts"):
            with self.subTest(legacy_path=path):
                self.assertNotIn(path, include)


if __name__ == "__main__":
    unittest.main()
