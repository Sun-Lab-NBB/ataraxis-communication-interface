"""Contains tests for the AI agent guard of the axci command-line interface."""

import click
import pytest
from click.testing import CliRunner

from ataraxis_communication_interface.interfaces.cli import _AGENT_REPLACEMENTS, axci_cli, _AgentGuardedGroup


@pytest.fixture(autouse=True)
def human_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Removes the AI agent environment variables, so that each test starts from a human caller."""
    for variable in ("CLAUDECODE", "CLAUDE_CODE_CHILD_SESSION", "ATARAXIS_AGENT_CLI"):
        monkeypatch.delenv(name=variable, raising=False)


def test_agent_replacements_cover_every_command() -> None:
    """Verifies that the replacement entries match the commands one to one and that every group is guarded."""
    commands = _collect_commands(group=axci_cli, path="axci")

    assert {path for path, command in commands.items() if not isinstance(command, click.Group)} == set(
        _AGENT_REPLACEMENTS
    )
    assert isinstance(axci_cli, _AgentGuardedGroup)
    assert all(
        isinstance(command, _AgentGuardedGroup) for command in commands.values() if isinstance(command, click.Group)
    )


@pytest.mark.parametrize(
    "environment, arguments, expected",
    [
        ({}, ["config", "show"], "show"),
        ({"CLAUDECODE": "1"}, ["config", "show"], "show"),
        ({"CLAUDE_CODE_CHILD_SESSION": "1", "ATARAXIS_AGENT_CLI": "1"}, ["config", "show"], "show"),
        ({"CLAUDE_CODE_CHILD_SESSION": "1"}, ["config", "show", "--help"], "show"),
        ({"CLAUDE_CODE_CHILD_SESSION": "1"}, ["mcp"], "mcp"),
        ({"CLAUDE_CODE_CHILD_SESSION": "1"}, ["config", "create"], "create"),
    ],
)
def test_agent_guard_allows(
    monkeypatch: pytest.MonkeyPatch, environment: dict[str, str], arguments: list[str], expected: str
) -> None:
    """Verifies that human, MCP server, override, help, and unreplaced command calls pass the guard."""
    for variable, value in environment.items():
        monkeypatch.setenv(name=variable, value=value)

    assert _resolve_command(arguments=arguments).name == expected


@pytest.mark.parametrize(
    "arguments, command, tool",
    [
        (["id"], "axci id", "list_microcontrollers_tool"),
        (["mqtt", "-h", "localhost"], "axci mqtt", "check_mqtt_broker_tool"),
        (["config", "show"], "axci config show", "read_extraction_config_tool"),
    ],
)
def test_agent_guard_refuses(monkeypatch: pytest.MonkeyPatch, arguments: list[str], command: str, tool: str) -> None:
    """Verifies that an AI agent's call to a replaced command is refused before the command runs."""
    monkeypatch.setenv(name="CLAUDE_CODE_CHILD_SESSION", value="1")

    result = CliRunner().invoke(cli=axci_cli, args=arguments)

    assert isinstance(result.exception, PermissionError)
    assert f"'{command}'" in str(result.exception)
    assert tool in str(result.exception)
    assert "ataraxis-communication-interface" in str(result.exception)
    assert "communication:cli-reference" in str(result.exception)


def _collect_commands(group: click.Group, path: str) -> dict[str, click.Command]:
    """Maps the full name of every command and subgroup below the group to its Click object."""
    commands: dict[str, click.Command] = {}
    for name, command in group.commands.items():
        commands[f"{path} {name}"] = command
        if isinstance(command, click.Group):
            commands.update(_collect_commands(group=command, path=f"{path} {name}"))
    return commands


def _resolve_command(arguments: list[str]) -> click.Command:
    """Resolves the command named by the arguments through each group's resolve_command() method, without running it."""
    context = click.Context(command=axci_cli, info_name="axci")
    group: click.Group = axci_cli
    remaining = arguments
    while True:
        _, command, remaining = group.resolve_command(ctx=context, args=remaining)
        assert command is not None
        if not isinstance(command, click.Group):
            return command
        context = click.Context(command=command, info_name=command.name, parent=context)
        group = command
