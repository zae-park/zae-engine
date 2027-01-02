import os
import shutil
import sys

import click
from .modules import TreeBuilder
from .modules import run_doctor

# Package structure will be changed in the future.
# zae_cli
#   | ---- main
#   | ---- tree - tree_builder.py
#   | ---- example - generator.py example_script.py

# https://ujuc.github.io/2019/08/15/writing_poetry_script/


@click.group()
def cli():
    """Main entry point for the CLI."""
    for stream in (sys.stdout, sys.stderr):
        # Files and pipes on Windows may not have the symbols of the output. Replace these instead of failing.
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")


@click.command()
def hello():
    """Prints information about the user."""
    print("My name is zae-park")


@click.command()
@click.option("--path", type=click.Path(exists=False), default=None, help="Path to save the example file.")
def example(path):
    """Generates an example file at the specified path or current directory."""
    if path:
        # Use the specified path
        destination_path = path
    else:
        # Default to the current directory
        destination_path = os.path.join(os.getcwd(), "zae_example.py")

    if os.path.isdir(destination_path):
        destination_path = os.path.join(destination_path, "zae_example.py")
    # Only a person can answer. Scripts replace the file as before.
    if os.path.exists(destination_path) and sys.stdin.isatty() and sys.stdout.isatty():
        click.confirm(f"{destination_path} exists. Replace it?", abort=True)
    shutil.copy(os.path.join(os.path.dirname(os.path.abspath(__file__)), "example_script.py"), destination_path)
    print(f"Generated snippet file at {destination_path}")
    print(f'Run it with: python "{destination_path}"')


@click.command()
def tree():
    """Prints the package structure."""
    TreeBuilder.print_tree(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "zae_engine"))


@click.command()
@click.option("--verbose", is_flag=True, help="Show detailed output.")
@click.option("--distributed", is_flag=True, help="Train small models with two processes. Takes about a minute.")
def doctor(verbose, distributed):
    """Prints the installation status and system information."""
    if distributed:
        from .modules.distributed_doctor import run_distributed_doctor

        if not run_distributed_doctor():
            raise SystemExit(1)
        return
    run_doctor(verbose=verbose)


@click.command(context_settings={"ignore_unknown_options": True, "allow_interspersed_args": False})
@click.option("--run", "name", help="Name of the run to show. The default is the latest one.")
@click.option("--list", "listing", is_flag=True, help="List the recorded runs.")
@click.option("--split", is_flag=True, help="Keep a shell below the charts. Needs tmux.")
@click.argument("command", nargs=-1, type=click.UNPROCESSED)
def watch(name, listing, split, command):
    """
    Shows charts and the progress of a training.

    With a COMMAND such as "python train.py", starts it in the background first. Closing the screen does not stop it.
    """
    from .modules.watch.command import run_watch

    run_watch(name, listing, split, command)


# Add commands to the CLI group
cli.add_command(hello)
cli.add_command(example)
cli.add_command(tree)
cli.add_command(doctor)
cli.add_command(watch)


if __name__ == "__main__":
    cli()

# python -m zae_cli.cli
# print("module run")
# cli_run(["snippet"])
