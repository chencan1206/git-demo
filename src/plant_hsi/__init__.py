"""Plant Hyperspectral Imaging Studio."""

# 单一来源：pyproject.toml 的 version。改版本时两处都要动，
# tests/unit/test_app.py 会断言二者一致，避免 About 对话框显示旧版本。
__version__ = "1.0.19"
__all__ = ["__version__"]
