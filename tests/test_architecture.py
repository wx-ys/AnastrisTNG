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
                    yield alias.name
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

    def test_local_readers_are_independent_of_remote_io(self):
        for module in ("TNGload", "TNGgroupcat", "TNGsnapshot", "TNGmergertree"):
            with self.subTest(module=module):
                self.assertFalse(self.graph[module] & {"TNGapi", "TNGsimulation", "_progress"})
