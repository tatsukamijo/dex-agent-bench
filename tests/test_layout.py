"""Checks of the repo itself: everything parses, and every file of ours that a script, module or README names exists."""
import ast, json, re, subprocess, sys, unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DIRS = "dex_agent_bench|clients|experiments|scripts|tools|tasks_dexverse|rax_backend|docs|reports"
PATH = re.compile(r"(?:(?<![\w./-])|(?<=\$SIM/)|(?<=\$HERE/)|(?<=\$HERE/\.\./\.\./)|(?<=\{ROOT\}/))((?:" + DIRS + r")/[\w./-]+\.(?:py|sh|sbatch|html|md|txt|json))(?![\w])")
MODULE = re.compile(r"-m ((?:dex_agent_bench|experiments)[\w.]*)")
OTHER_REPOS = {"scripts/doctor.sh", "scripts/configure_auto_research.py", "scripts/start_auto_research_agent.sh",    # RAX
               "scripts/make_task_prompt.py", "scripts/record_demos.py", "scripts/convert_usd.py"}                    # PCP, DexVerse, Isaac Lab
SKIP = ("third_party/", "rax_backend/patches/", "rax_backend/agent_skills/", "clients/", "tests/")


def files(*ext):
    out = subprocess.run(["git", "-C", str(ROOT), "ls-files"], capture_output=True, text=True, check=True).stdout.split("\n")
    return [f for f in out if f.endswith(ext) and not f.startswith(SKIP) and (ROOT / f).is_file()]


class Layout(unittest.TestCase):
    def test_python_parses(self):
        for f in files(".py"):
            ast.parse((ROOT / f).read_text(), f)

    def test_shell_parses(self):
        for f in files(".sh", ".sbatch"):
            r = subprocess.run(["bash", "-n", str(ROOT / f)], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, f"{f}: {r.stderr}")

    def test_named_files_exist(self):
        missing = [f"{f}: {p}" for f in files(".py", ".sh", ".sbatch", ".md", ".html") for p in PATH.findall(re.sub(r"\[(\w)\]", r"\1", (ROOT / f).read_text()))      # pkill patterns: [y]am_server.py
                   if p not in OTHER_REPOS and not (ROOT / p).exists()]
        self.assertEqual(missing, [])

    def test_modules_exist(self):
        missing = []
        for f in files(".py", ".sh", ".sbatch", ".md"):
            for m in MODULE.findall((ROOT / f).read_text()):
                p = ROOT / m.rstrip(".").replace(".", "/")
                if not (p.with_suffix(".py").exists() or p.is_dir()):
                    missing.append(f"{f}: {m}")
        self.assertEqual(missing, [])

    def test_imports_between_our_modules(self):
        missing = []
        for f in files(".py"):
            for n in ast.walk(ast.parse((ROOT / f).read_text())):
                if isinstance(n, ast.ImportFrom) and (n.module or "").split(".")[0] == "dex_agent_bench" and not n.level:
                    base = ROOT / n.module.replace(".", "/")
                    if not (base.with_suffix(".py").exists() or base.is_dir()):
                        missing.append(f"{f}: {n.module}")
                    elif base.is_dir():
                        missing += [f"{f}: {n.module}.{a.name}" for a in n.names if not (base / f"{a.name}.py").exists() and not (base / a.name).is_dir()]
        self.assertEqual(missing, [])


class Benchmark(unittest.TestCase):
    def test_task_lists_match_the_configuration(self):
        from dex_agent_bench import configs
        listed = [line.split()[0] for p in sorted((ROOT / "scripts/bench/task_lists").glob("*.txt")) for line in p.read_text().splitlines() if line.strip()]
        self.assertEqual(sorted(listed), sorted(configs.ROBOCURVE_TASKS))
        for t in configs.DEXVERSE_TASKS:
            self.assertTrue(json.loads((ROOT / "tasks_dexverse" / t / "task.json").read_text())["instruction"])

    def test_robocurve_submodule_has_the_tasks(self):
        from dex_agent_bench import configs
        tasks = ROOT / "third_party" / "benchmark-tasks" / "tasks"
        if not tasks.is_dir():
            self.skipTest("submodule not checked out")
        for t in configs.ROBOCURVE_TASKS:
            self.assertTrue(json.loads((tasks / t / "task.json").read_text())["instruction"], t)

    def test_every_client_is_complete(self):
        for name in ("yam", "yam_sharpa"):
            for f in ("README.md", "robot.py"):
                self.assertTrue((ROOT / "clients" / name / f).is_file(), f"{name}/{f}")


if __name__ == "__main__":
    unittest.main()
