import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import launcher


class TestLauncher(unittest.TestCase):
    def test_resolve_pkg_root_dev_repo_vs_portable_app(self):
        """开发仓根目录保持返回 app_dir；仅当 app_dir 名为 app 且上层有特征文件时回退 parent。"""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            # 1. 便携包布局：<root>/app/launcher.py 且 <root>/.env.example 存在
            (root / ".env.example").write_text("LLM_API_KEY=\n", encoding="utf-8")
            portable_app = root / "app"
            portable_app.mkdir()
            self.assertEqual(launcher._resolve_pkg_root(portable_app), root)

            # 2. 开发仓布局：<root>/repo/launcher.py，即使上层有 .env.example 也不回退
            dev_repo = root / "repo"
            dev_repo.mkdir()
            self.assertEqual(launcher._resolve_pkg_root(dev_repo), dev_repo)

    def test_cli_mode_without_workspace_yaml_no_key_error(self):
        """无 workspace.yaml 时不注入不存在的 WORKSPACE_CONFIG，且 cli 模式不抛 KeyError。"""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            repo = Path(tmp)
            (repo / ".env").write_text("LLM_API_KEY=test\n", encoding="utf-8")
            fake_launcher = repo / "launcher.py"
            fake_launcher.write_text("", encoding="utf-8")

            saved = {k: os.environ.pop(k, None) for k in ("ENV_FILE", "WORKSPACE_CONFIG", "MODEL_CACHE_DIR")}
            try:
                with (
                    patch.object(launcher, "__file__", str(fake_launcher)),
                    patch("sys.argv", ["launcher.py", "cli"]),
                    patch("core.preflight.main", return_value=0),
                    patch("subprocess.call", return_value=0) as mock_call,
                ):
                    rc = launcher.main()
                self.assertEqual(rc, 0)
                self.assertNotIn("WORKSPACE_CONFIG", os.environ)
                called_cmd = mock_call.call_args[0][0]
                self.assertNotIn("--config", called_cmd)
            finally:
                for k, v in saved.items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v


if __name__ == "__main__":
    unittest.main()
