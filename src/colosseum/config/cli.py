"""Parse experiment options without expanding unrelated task schemas."""

import dataclasses
import sys
from typing import Annotated, TypeVar

import tyro

from colosseum.config.types.task import TaskConfig, check_task_arg, get_task, list_tasks

T = TypeVar("T")


def experiment_cli(config_type: type[T], *, args: list[str] | None = None) -> T:
  argv = list(sys.argv[1:] if args is None else args)
  check_task_arg(argv)
  task_args = [arg for arg in argv if arg.startswith("task:")]
  if "-h" in argv or "--help" in argv:
    _print_help(config_type, task_args)
  if len(task_args) != 1:
    return tyro.cli(config_type, args=argv, config=(tyro.conf.CascadeSubcommandArgs,))

  task_arg = task_args[0]
  task = get_task(task_arg.removeprefix("task:"))
  selected_type = dataclasses.make_dataclass(
    config_type.__name__,
    [("task", Annotated[type(task), tyro.conf.AvoidSubcommands], dataclasses.field(default_factory=lambda: task))],
    bases=(config_type,),
    frozen=True,
  )
  argv.remove(task_arg)
  return tyro.cli(selected_type, args=argv, config=(tyro.conf.CascadeSubcommandArgs,))


def _print_help(config_type: type, task_args: list[str]) -> None:
  """Help with the script's own flags only; the task's config tree is left out."""
  task = task_args[0] if task_args else "task:NAME"
  help_type = dataclasses.make_dataclass(
    config_type.__name__,
    [("task", tyro.conf.Suppress[TaskConfig],
      dataclasses.field(default_factory=lambda: get_task(list_tasks()[0])))],
    bases=(config_type,),
    frozen=True,
  )
  description = f"Usage: {task} [OPTIONS]\n\nTasks: {', '.join(list_tasks())}"
  tyro.cli(help_type, args=["--help"], description=description)
