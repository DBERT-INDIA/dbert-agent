
import pytest

from src.tools.permissions import (
    PermissionLevel,
    validate_workspace_id,
    get_permissions_file,
)


@pytest.mark.parametrize(
    "workspace_id",
    [
        "../outside",
        "../../etc",
        "workspace/../../secret",
        "",
        " ",
        "workspace name",
        "workspace\\secret",
    ],
)
def test_rejects_unsafe_workspace_ids(workspace_id):
    with pytest.raises(ValueError):
        validate_workspace_id(workspace_id)


@pytest.mark.parametrize(
    "workspace_id",
    [
        "workspace1",
        "user_123",
        "project-alpha",
        "ABC_123",
    ],
)
def test_accepts_valid_workspace_ids(workspace_id):
    assert validate_workspace_id(workspace_id) == workspace_id


def test_rejects_non_string_workspace_id():
    with pytest.raises(ValueError):
        validate_workspace_id(None)


def test_rejects_workspace_id_longer_than_64_characters():
    with pytest.raises(ValueError):
        validate_workspace_id("a" * 65)


def test_permissions_file_stays_inside_workspace(tmp_path):
    permissions_file = get_permissions_file(
        "student_123",
        tmp_path,
    )

    expected_directory = tmp_path / "workspaces" / "student_123"

    assert permissions_file.parent == expected_directory
    assert permissions_file.name == "permissions.json"
    assert permissions_file.parent.is_dir()


def test_permission_levels_remain_available():
    assert PermissionLevel.OFF.value == "off"
    assert PermissionLevel.ASK_EVERY_TIME.value == "ask_every_time"
    assert PermissionLevel.ASK_ONCE.value == "ask_once"
    assert PermissionLevel.ALWAYS_ALLOW.value == "always_allow"
