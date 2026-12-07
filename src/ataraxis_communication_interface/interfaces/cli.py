"""Provides the Command Line Interface (CLI) installed into the Python environment together with the library."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal
from pathlib import Path
from functools import wraps

import click
from ataraxis_base_utilities import LogLevel, console, guard_agent_call

from .mcp_server import run_server as run_mcp
from ..communication import MQTTCommunication
from ..orchestration import run_log_processing_pipeline
from ..microcontroller import ExtractionConfig, create_extraction_config, discover_microcontrollers

if TYPE_CHECKING:
    from collections.abc import Callable

console.enable()

_CONTEXT_SETTINGS: dict[str, int] = {"max_content_width": 120}
"""Ensures that displayed Click help messages are formatted according to the lab standard."""

_MCP_SERVER: str = "ataraxis-communication-interface"
"""The name of the MCP server whose tools replace the CLI commands for AI agents."""

_CLI_REFERENCE_SKILL: str = "communication:cli-reference"
"""The name of the skill that documents when an AI agent may run a CLI command."""

_AGENT_REPLACEMENTS: dict[str, str | None] = {
    "axci id": "the list_microcontrollers_tool tool",
    "axci mqtt": "the check_mqtt_broker_tool tool",
    "axci config create": None,
    "axci config show": "the read_extraction_config_tool tool",
    "axci process": "the prepare_log_processing_batch_tool and execute_log_processing_jobs_tool tools",
    "axci mcp": None,
}
"""Maps the full name of every CLI command to the MCP tools that replace it for AI agents, or to None for a command
that AI agents may run."""


def _report_command_failure[**P](command: Callable[P, None]) -> Callable[P, None]:
    """Reports the failure of a command through the console instead of an interpreter traceback.

    Notes:
        A traceback buries the message under a stack the user of a command line tool cannot act on.

        A Click exception passes through, so the usage errors a command body raises keep the usage banner and the
        exit status Click gives its own parameter validation. A caller therefore reads one exit status for every
        malformed invocation, whether Click or a command body detected it.

    Args:
        command: The command function to wrap.

    Returns:
        The wrapped command, which reports any other exception its body raises and returns normally.
    """

    @wraps(command)
    def report(*args: P.args, **kwargs: P.kwargs) -> None:
        try:
            command(*args, **kwargs)
        except click.ClickException:
            raise
        except Exception as error:
            console.echo(message=str(error), level=LogLevel.ERROR)

    return report


class _AgentGuardedGroup(click.Group):
    """Refuses an AI agent's call to any subcommand replaced by an MCP tool."""

    group_class = type
    """Makes every subgroup declared through this group's group() decorator a guarded group as well."""

    def resolve_command(
        self, ctx: click.Context, args: list[str]
    ) -> tuple[str | None, click.Command | None, list[str]]:
        """Resolves the called subcommand, refusing an AI agent's call to a command replaced by an MCP tool.

        Args:
            ctx: The context of this group's invocation.
            args: The remaining command-line arguments, starting with the subcommand name.

        Returns:
            A tuple of the subcommand name, the subcommand, and the arguments that follow the subcommand name.

        Raises:
            PermissionError: If an AI agent calls a command replaced by an MCP tool.
        """
        name, command, remaining = super().resolve_command(ctx=ctx, args=args)
        if command is None or isinstance(command, click.Group):
            return name, command, remaining

        command_path = f"{ctx.command.name} {command.name}"
        parent = ctx.parent
        while parent is not None:
            command_path = f"{parent.command.name} {command_path}"
            parent = parent.parent

        # Forwards only Click's own help flags, since the guard lets through any call carrying '-h', which this CLI
        # never treats as a help request.
        guard_agent_call(
            server=_MCP_SERVER,
            command=command_path,
            replacement=_AGENT_REPLACEMENTS[command_path],
            skill=_CLI_REFERENCE_SKILL,
            arguments=[argument for argument in remaining if argument in ctx.help_option_names],
        )
        return name, command, remaining


@click.group("axci", cls=_AgentGuardedGroup, context_settings=_CONTEXT_SETTINGS)
def axci_cli() -> None:
    """Serves as the entry-point for interfacing with all interactive components of the
    ataraxis-communication-interface (AXCI) library.
    """


@axci_cli.command("id")
@click.option(
    "-b",
    "--baudrate",
    type=int,
    default=115200,
    show_default=True,
    help="The baudrate to use for communication during identification. Only used by microcontrollers that communicate "
    "via the UART serial interface, and ignored by microcontrollers that use the USB interface.",
)
@_report_command_failure
def identify(baudrate: int) -> None:
    """Discovers all connected Arduino or Teensy microcontrollers running the ataraxis-micro-controller library.

    Use this command to identify the hardware available to the local host-machine.
    """
    # Announces the scan before it runs, because probing every port takes seconds and the operator would
    # otherwise face a silent terminal for the whole scan.
    console.echo(
        message=f"Evaluating serial ports at baudrate {baudrate}, this may take a moment...", level=LogLevel.INFO
    )
    controllers = discover_microcontrollers(baudrate=baudrate)

    if not controllers:
        console.echo(message="No valid serial ports detected.")
        return

    for count, controller in enumerate(controllers, start=1):
        if controller.error_message is not None:
            console.echo(
                message=f"{count}: {controller.port} -> {controller.description} "
                f"[Connection Failed: {controller.error_message}]"
            )
        elif controller.controller_id is None:
            console.echo(message=f"{count}: {controller.port} -> {controller.description} [No microcontroller]")
        else:
            console.echo(
                message=f"{count}: {controller.port} -> {controller.description} "
                f"[Microcontroller ID: {controller.controller_id}]"
            )


@axci_cli.command("mqtt")
@click.option(
    "-h",
    "--host",
    type=str,
    default="127.0.0.1",
    show_default=True,
    help="The IP address or hostname of the MQTT broker.",
)
@click.option(
    "-p",
    "--port",
    type=int,
    default=1883,
    show_default=True,
    help="The socket port used by the MQTT broker.",
)
@_report_command_failure
def check_mqtt(host: str, port: int) -> None:
    """Checks whether an MQTT broker is reachable at the specified host and port.

    Attempts to connect to the MQTT broker and reports the result. Use this command to verify MQTT broker
    availability before running code that depends on MQTT communication.
    """
    console.echo(message=f"Checking MQTT broker connectivity at {host}:{port}...")

    mqtt_client = MQTTCommunication(ip=host, port=port)

    try:
        mqtt_client.connect()
        console.echo(message=f"MQTT broker at {host}:{port} is reachable.", level=LogLevel.SUCCESS)
        mqtt_client.disconnect()
    except ConnectionError:
        console.echo(
            message=f"MQTT broker at {host}:{port} is not reachable. Ensure the broker is running and the "
            f"host/port are correct.",
            level=LogLevel.ERROR,
        )


@axci_cli.group("config")
def config_group() -> None:
    """Manages extraction configuration files for the log processing pipeline."""


@config_group.command("create")
@click.option(
    "-m",
    "--manifest-path",
    required=True,
    type=click.Path(exists=True, file_okay=True, dir_okay=False, readable=True, path_type=Path),
    help="The path to the microcontroller_manifest.yaml file to generate the config from.",
)
@click.option(
    "-o",
    "--output-path",
    required=True,
    type=click.Path(exists=False, file_okay=True, dir_okay=False, writable=True, path_type=Path),
    help="The path to the output .yaml file where to save the generated configuration data.",
)
@_report_command_failure
def config_create(manifest_path: Path, output_path: Path) -> None:
    """Generates a precursor extraction configuration from a microcontroller manifest.

    Writes the configuration to the requested output path with all controllers and modules populated from the
    manifest, but with empty event codes that must be filled in before processing. Edit the generated file to
    specify the event codes for each module entry. Kernel extraction is left unconfigured, so a user who wants
    kernel messages adds a kernel entry with its own event codes.
    """
    config = create_extraction_config(manifest_path=manifest_path)
    config.to_yaml(file_path=output_path)
    console.echo(
        message=f"Extraction config written to {output_path}. Fill in event_codes before processing.",
        level=LogLevel.SUCCESS,
    )


@config_group.command("show")
@click.option(
    "-c",
    "--config-path",
    required=True,
    type=click.Path(exists=True, file_okay=True, dir_okay=False, readable=True, path_type=Path),
    help="The path to the extraction configuration .yaml file to display.",
)
@_report_command_failure
def config_show(config_path: Path) -> None:
    """Displays the contents of an extraction configuration file.

    Reads the specified .yaml file and prints each controller's modules, event codes, and kernel settings.
    """
    config = ExtractionConfig.from_yaml(file_path=config_path)

    console.echo(message=f"Extraction config: {config_path}", level=LogLevel.INFO)
    for controller in config.controllers:
        console.echo(message=f"  Controller ID: {controller.controller_id}")
        for module in controller.modules:
            console.echo(
                message=f"    Module ({module.module_type}, {module.module_id}): events={list(module.event_codes)}"
            )
        if controller.kernel is not None:
            console.echo(message=f"    Kernel: events={list(controller.kernel.event_codes)}")
        else:
            console.echo(message="    Kernel: not configured")


@axci_cli.command("process")
@click.option(
    "-ld",
    "--log-directory",
    required=True,
    type=click.Path(exists=True, file_okay=False, dir_okay=True, readable=True, path_type=Path),
    help="The path to the root directory to search for .npz log archives. Typically this is the root directory of the "
    "processed recording session.",
)
@click.option(
    "-od",
    "--output-directory",
    required=True,
    type=click.Path(exists=False, file_okay=False, dir_okay=True, writable=True, path_type=Path),
    help="The path to the directory where processed output files are written. Created automatically if it "
    "does not exist. All processed data is saved under microcontroller_data subdirectory created under this target "
    "output directory.",
)
@click.option(
    "-c",
    "--config",
    required=True,
    type=click.Path(exists=True, file_okay=True, dir_okay=False, readable=True, path_type=Path),
    help="The path to the .yaml file specifying which controllers, modules, and events to extract.",
)
@click.option(
    "-id",
    "--job-id",
    type=str,
    default=None,
    help="The canonical hexadecimal identifier of the single job to run. If provided, runs only the matching job, "
    "which is the target an external scheduler names when it dispatches one unit of work.",
)
@click.option(
    "-s",
    "--specifier",
    type=str,
    multiple=True,
    help="Controller ID to process. Repeat to specify multiple IDs. If not provided, processes every controller the "
    "extraction config declares. Ignored when a job ID selects the work.",
)
@click.option(
    "-w",
    "--workers",
    type=int,
    default=-1,
    show_default=True,
    help="The worker processes each job receives. Set to -1 (default) to resolve the width from the archive's "
    "message count, which yields a single worker for a small archive and the declared per-job allocation of 4 "
    "cores for a large one.",
)
@click.option(
    "-np",
    "--no-progress",
    is_flag=True,
    default=False,
    show_default=True,
    help="Determines whether to suppress the progress bars during data extraction. The progress bars are displayed by "
    "default.",
)
@_report_command_failure
def process_log_archives(
    log_directory: Path,
    output_directory: Path,
    config: Path,
    job_id: str | None,
    specifier: tuple[str, ...],
    *,
    workers: int,
    no_progress: bool,
) -> None:
    """Processes MicroControllerInterface log archives to extract hardware module and kernel message data.

    Extracts data as specified by the extraction configuration and writes the results to feather (IPC) files.
    Targets a single recording and runs its archives one at a time. Controller IDs in the extraction config
    determine which archives are processed. Passing a job ID runs that single job alone, which is how an external
    scheduler dispatches one unit of work. Requires an extraction configuration .yaml file, which 'axci config
    create' generates from a manifest. Use the MCP server to orchestrate batches spanning many recordings.
    """
    run_log_processing_pipeline(
        log_directory=log_directory,
        output_directory=output_directory,
        config=config,
        job_id=job_id,
        source_ids=list(specifier) if specifier else None,
        workers=workers,
        display_progress=not no_progress,
    )


@axci_cli.command("mcp")
@click.option(
    "-t",
    "--transport",
    type=click.Choice(["stdio", "streamable-http"]),
    default="stdio",
    show_default=True,
    help="The transport protocol to use for MCP communication. Use 'stdio' for standard input/output communication "
    "(default, recommended for Claude Desktop integration) or 'streamable-http' for HTTP-based communication.",
)
@_report_command_failure
def run_mcp_server(transport: Literal["stdio", "streamable-http"]) -> None:
    """Starts the Model Context Protocol (MCP) server for agentic interaction with the library.

    The MCP server exposes microcontroller discovery, MQTT connectivity checking, log archive assembly, recording
    discovery, microcontroller manifest management, extraction configuration management, log data processing, output
    verification, output cleanup, and event querying through the MCP protocol. The exposed tools enable AI agents to
    programmatically interact with the library.
    """
    # The stdio transport carries the JSON-RPC message stream over stdout, which is also where the console writes
    # every message up to the WARNING level. Silencing the console keeps library output out of that stream, as a
    # single logged line renders the message it interleaves with unparsable for the connected client.
    if transport == "stdio":
        console.disable()
    else:
        console.echo(message=f"Starting AXCI MCP server with {transport} transport...", level=LogLevel.INFO)

    run_mcp(transport=transport)
