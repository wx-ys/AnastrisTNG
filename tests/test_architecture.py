"""Executable dependency boundaries for the first-party package."""
import ast
import unittest
from pathlib import Path


SOURCE = Path(__file__).resolve().parents[1] / "src" / "AnastrisTNG"


def dependencies(tree):
    """Include imports nested in functions and both package import spellings."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("AnastrisTNG."):
                    yield alias.name.split(".")[1]
                elif alias.name == "AnastrisTNG":
                    yield "__init__"
        elif isinstance(node, ast.ImportFrom):
            name = node.module or ""
            if node.level and name:
                yield name.split(".")[0]
            elif node.level or name == "AnastrisTNG":
                for alias in node.names:
                    is_module = (SOURCE / (alias.name + ".py")).is_file() or (SOURCE / alias.name).is_dir()
                    yield alias.name if is_module else "__init__"
            elif name.startswith("AnastrisTNG."):
                yield name.split(".")[1]


class ArchitectureTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trees = {p.stem: ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
                     for p in SOURCE.glob("*.py")}
        cls.graph = {name: set(dependencies(tree)) for name, tree in cls.trees.items()}

    def test_no_import_cycles(self):
        complete = set()

        def visit(module, path):
            if module in path:
                self.fail("Import cycle " + " -> ".join(path + [module]))
            if module in complete:
                return
            for target in sorted(self.graph[module] & self.graph.keys()):
                visit(target, path + [module])
            complete.add(module)

        for module in self.graph:
            visit(module, [])

    def test_foundations_do_not_import_application_code(self):
        for module in ("_progress", "TNGparticlecache", "TNGunits", "Anatools"):
            with self.subTest(module=module):
                self.assertEqual(self.graph[module], set())
        self.assertEqual(self.graph["_gravity"], {"pytreegrav"})

    def test_local_readers_are_independent_of_remote_io(self):
        for module in ("TNGload", "TNGgroupcat", "TNGsnapshot", "TNGmergertree"):
            with self.subTest(module=module):
                self.assertFalse(self.graph[module] & {"TNGapi", "TNGsimulation", "_progress"})

    def test_no_implicit_exports_or_mutable_argument_defaults(self):
        for module, tree in self.trees.items():
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    self.assertFalse(any(alias.name == "*" for alias in node.names),
                                     f"{module}:{node.lineno} imports *")
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                    for arg in node.args.defaults + node.args.kw_defaults:
                        self.assertNotIsInstance(arg, (ast.Dict, ast.List, ast.Set),
                                                 f"{module}:{node.lineno} has a mutable default")

    def test_unique_literal_mapping_keys(self):
        for module, tree in self.trees.items():
            for node in ast.walk(tree):
                if isinstance(node, ast.Dict):
                    keys = [k.value for k in node.keys if isinstance(k, ast.Constant)]
                    self.assertEqual(len(keys), len(set(keys)),
                                     f"{module}:{node.lineno} shadows a literal dictionary key")

    def test_public_entry_points_have_one_owner(self):
        import AnastrisTNG as package

        for module, names in (
            (package.TNGsimulation, ("Snapshot",)),
            (package.TNGhalo, ("Halo", "Halos")),
            (package.TNGsubhalo, ("Subhalo", "Subhalos")),
            (package.TNGtools, ("IDFinder", "find_by_id", "findtracer", "profile", "Profile_1D")),
            (package.TNGmergertree, ("merger_history", "galaxy_evolution", "halo_evolution")),
            (package.Anatools, ("Orbit", "MoI_shape", "ang_mom")),
            (package.TNGunits, ("snapshot_units", "groupcat_units", "RUN_DEFAULTS")),
        ):
            for name in names:
                with self.subTest(name=name):
                    self.assertIs(getattr(package, name), getattr(module, name))

    def test_internal_modules_cannot_import_through_the_package(self):
        for name, edges in self.graph.items():
            self.assertNotIn("__init__", edges, name)
        for statement in ("from AnastrisTNG import Snapshot", "from . import Snapshot",
                          "import AnastrisTNG as tng", "from AnastrisTNG import *"):
            self.assertEqual(set(dependencies(ast.parse(statement))), {"__init__"})

    def test_no_bare_exception_handlers(self):
        for module, tree in self.trees.items():
            for node in ast.walk(tree):
                if isinstance(node, ast.ExceptHandler):
                    self.assertIsNotNone(node.type, f"{module}:{node.lineno} catches every exception")
