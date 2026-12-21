"""Checks for the Windows setup tool's static metadata and bundle list."""

from __future__ import annotations

from pathlib import Path

from tools import installer

ROOT = Path(__file__).resolve().parent.parent


def test_installer_version_matches_app():
    from core import __version__
    assert installer.APP_VERSION == __version__
    assert installer.SETUP_VERSION == __version__


def test_installer_points_at_the_public_repository():
    assert installer.REPO_URL == "https://github.com/3Dlineart/Core-Repo"


def test_every_bundled_item_exists_in_the_source_tree():
    for item in installer.BUNDLED_ITEMS:
        path = ROOT / item
        assert path.exists(), f"bundled item missing: {item}"


def test_default_install_dir_is_per_user():
    path = installer.default_install_dir()
    assert path.name == "LineForge"
    assert path.parent.name == "Programs"


def test_uninstall_registry_key_is_scoped_to_the_user():
    assert installer.UNINSTALL_KEY.startswith(
        "Software\\Microsoft\\Windows\\CurrentVersion\\Uninstall\\")
