from pathlib import Path
from src.core.patch_ops import _apply_patch


def test_apply_new_file_patch(tmp_path: Path):
    # Create a git repo structure in tmp_path so git add succeeds
    import subprocess
    subprocess.run(["git", "init"], cwd=tmp_path, capture_output=True, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=tmp_path, capture_output=True, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=tmp_path, capture_output=True, check=True)

    diff_content = """diff --git a/src/cli/new_feature.py b/src/cli/new_feature.py
new file mode 100644
--- /dev/null
+++ b/src/cli/new_feature.py
@@ -0,0 +1,3 @@
+import os
+import sys
+print("hello")
"""
    patch_file = tmp_path / "sparkleforge.patch"
    patch_file.write_text(diff_content, encoding="utf-8")

    success, err = _apply_patch(patch_file, cwd=tmp_path)
    assert success, f"New file patch apply failed: {err}"
    
    created_file = tmp_path / "src" / "cli" / "new_feature.py"
    assert created_file.exists()
    assert 'print("hello")' in created_file.read_text(encoding="utf-8")
