"""Helper to get Git branch and commit hash"""

import logging
import subprocess

logging.basicConfig(level=logging.INFO)


def get_git_info():
    """Get Git info including dirty state."""
    try:
        branch = subprocess.check_output(
            ['git', 'rev-parse', '--abbrev-ref', 'HEAD'],
            stderr=subprocess.STDOUT,
            text=True
        ).strip()

        commit_hash = subprocess.check_output(
            ['git', 'rev-parse', '--short', 'HEAD'],
            stderr=subprocess.STDOUT,
            text=True
        ).strip()

        # Check if working directory is dirty
        dirty = subprocess.check_output(
            ['git', 'status', '--porcelain'],
            stderr=subprocess.STDOUT,
            text=True
        ).strip()

        if dirty:
            commit_hash += "-dirty"

        return branch, commit_hash

    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown", "unknown"


def _log_git_info():
    branch, commit = get_git_info()
    logging.info(f"Running from branch: {branch}, commit: {commit}")


_log_git_info()
