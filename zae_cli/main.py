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


# Add commands to the CLI group
cli.add_command(hello)
cli.add_command(example)
cli.add_command(tree)
cli.add_command(doctor)


if __name__ == "__main__":
    cli()

# python -m zae_cli.cli
# print("module run")
# cli_run(["snippet"])
