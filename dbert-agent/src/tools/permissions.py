
import os
import json
import logging
import re
import tempfile
from enum import Enum
from pathlib import Path

logger = logging.getLogger("dbert.tools.permissions")


class PermissionLevel(str, Enum):
    OFF = "off"
    ASK_EVERY_TIME = "ask_every_time"
    ASK_ONCE = "ask_once"
    ALWAYS_ALLOW = "always_allow"


def validate_workspace_id(workspace_id: str) -> str:
    """
    Validate workspace IDs to prevent path traversal.

    Only letters, numbers, underscores, and hyphens are allowed.
    """
    if not isinstance(workspace_id, str):
        raise ValueError("Workspace ID must be a string")

    if not workspace_id or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", workspace_id):
        raise ValueError("Invalid workspace ID")

    return workspace_id


def get_permissions_file(workspace_id: str, app_dir: Path = None) -> Path:
    workspace_id = validate_workspace_id(workspace_id)

    if app_dir is None:
        base_dir = Path.home() / ".dbert" / "workspaces"
    else:
        base_dir = Path(app_dir) / "workspaces"

    base_dir.mkdir(parents=True, exist_ok=True)
    workspace_dir = base_dir / workspace_id

    workspace_dir.mkdir(parents=True, exist_ok=True)

    return workspace_dir / "permissions.json"


def get_tool_permission(
    tool_name: str,
    workspace_id: str,
    config_manager
) -> PermissionLevel:
    """
    Checks the permission level for a tool in a workspace.
    Falls back to the global default if no valid override exists.
    """
    default_level_str = (
        config_manager.config.get("permissions", {})
        .get("default_level", "ask_every_time")
    )

    try:
        default_level = PermissionLevel(default_level_str)
    except ValueError:
        default_level = PermissionLevel.ASK_EVERY_TIME

    permissions_file = get_permissions_file(
        workspace_id, config_manager.app_dir
    )

    if permissions_file.exists():
        try:
            with open(permissions_file, "r", encoding="utf-8") as f:
                data = json.load(f)

            if isinstance(data, dict) and tool_name in data:
                try:
                    return PermissionLevel(data[tool_name])
                except ValueError:
                    logger.warning("Invalid permission value for tool '%s'", tool_name)

        except (OSError, json.JSONDecodeError) as e:
            logger.error("Failed to read permissions file: %s", e)

    return default_level


def set_tool_permission(
    tool_name: str,
    level: PermissionLevel,
    workspace_id: str,
    config_manager
) -> None:
    """
    Persists a permission level choice safely and atomically.
    """
    if not isinstance(tool_name, str) or not tool_name.strip():
        raise ValueError("Tool name must be a non-empty string")

    if not isinstance(level, PermissionLevel):
        raise ValueError("Invalid permission level")

    permissions_file = get_permissions_file(
        workspace_id, config_manager.app_dir
    )

    data = {}

    if permissions_file.exists():
        try:
            with open(permissions_file, "r", encoding="utf-8") as f:
                loaded_data = json.load(f)

            if isinstance(loaded_data, dict):
                data = loaded_data

        except (OSError, json.JSONDecodeError) as e:
            logger.error("Failed to read permissions before writing: %s", e)

    data[tool_name] = level.value

    fd = None
    tmp = None

    try:
        fd, tmp = tempfile.mkstemp(
            dir=str(permissions_file.parent),
            suffix=".tmp"
        )

        with os.fdopen(fd, "w", encoding="utf-8") as f:
            fd = None
            json.dump(data, f, indent=2)
            f.flush()
            os.fsync(f.fileno())

        os.replace(tmp, str(permissions_file))
        tmp = None

        logger.info(
            "Updated permission for tool '%s' in workspace '%s'",
            tool_name,
            workspace_id
        )

    except OSError as e:
        logger.error("Failed to write permissions update: %s", e)
        raise

    finally:
        if fd is not None:
            os.close(fd)

        if tmp is not None:
            try:
                os.unlink(tmp)
            except OSError:
                pass
