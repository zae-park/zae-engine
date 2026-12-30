"""Validate declared add-on relationships and find a deterministic application order."""

from typing import Dict, List, Sequence, Tuple

from ._lifecycle import AddOnSpec, describe_addon


class AddOnError(ValueError):
    """Raised before anything is applied when add-ons cannot be combined.

    Examples
    --------
    >>> from zae_engine.trainer import Trainer
    >>> from zae_engine.trainer.addons import AddOnError, AddOnSpec, LifecycleAddon
    >>> class Uploader(LifecycleAddon):
    ...     addon_spec = AddOnSpec("my_project.uploader", requires={"storage"})
    ...
    >>> try:
    ...     Trainer.add_on(Uploader)
    ... except AddOnError as error:
    ...     print("Cannot be combined:", "storage" in str(error))
    ...
    Cannot be combined: True
    """


class AddOnMerger:
    """
    Check a combination of add-ons and order it without applying anything.

    Trainer.add_on uses this class. Use it directly to preview the order.

    Parameters
    ----------
    trainer_cls : type, optional
        Trainer class that the add-ons will extend. Its installed add-ons take part in every
        check but keep their position.

    Notes
    -----
    - A provider comes before the add-ons that require or optionally use its capability.
      before and after add further constraints. IDs that are not installed are ignored there.
    - Otherwise the given order is kept, so add-ons without declarations never swap places.
    - Undeclared interactions between method overrides cannot be detected.

    Examples
    --------
    >>> from zae_engine.trainer import Trainer
    >>> from zae_engine.trainer.addons import AddOnMerger, AddOnSpec, LifecycleAddon, StateManagerAddon
    >>> class Notifier(LifecycleAddon):
    ...     addon_spec = AddOnSpec("my_project.notifier", after={"zae.state_manager"})
    ...
    >>> [addon.__name__ for addon in AddOnMerger(Trainer).resolve(Notifier, StateManagerAddon)]
    ['StateManagerAddon', 'Notifier']
    """

    def __init__(self, trainer_cls: type = None):
        self.installed: Tuple[Tuple[type, AddOnSpec], ...] = getattr(trainer_cls, "_installed_addons", ())

    def resolve(self, *add_ons: type) -> Tuple[type, ...]:
        """
        Return the add-ons in the order in which they must be applied.

        Raises
        ------
        AddOnError
            If an add-on is repeated, a capability is missing, ambiguous or exclusive to another
            add-on, a conflict is declared, or no valid order exists. All problems of the
            combination are listed. Order is checked once the combination itself is valid.
        """
        entries = [*self.installed, *((a if isinstance(a, type) else type(a), describe_addon(a)) for a in add_ons)]
        specs = [spec for _, spec in entries]
        providers: Dict[str, List[int]] = {}
        for i, spec in enumerate(specs):
            for capability in spec.provides:
                providers.setdefault(capability, []).append(i)

        problems = [
            *self._duplicates(entries),
            *self._conflicts(specs),
            *self._capabilities(specs, providers),
        ]
        if problems:
            raise AddOnError("Cannot combine add-ons:\n" + "\n".join(f"- {p}" for p in problems))
        fixed = len(self.installed)
        order = self._order(specs, self._edges(specs, providers), fixed)
        return tuple(add_ons[i - fixed] for i in order)

    @staticmethod
    def _duplicates(entries):
        seen: Dict[str, List[type]] = {}
        problems = []
        for add_on, spec in entries:
            same = seen.setdefault(spec.id, [])
            # Different legacy classes made by one factory share a qualified name. They stay allowed.
            declared = getattr(add_on, "addon_spec", None) is not None
            if add_on in same or (declared and same):
                problems.append(f"{spec.id!r} is already installed or listed twice. Keep one.")
            same.append(add_on)
        return problems

    @staticmethod
    def _conflicts(specs):
        ids = {spec.id for spec in specs}
        pairs = {tuple(sorted((spec.id, other))) for spec in specs for other in spec.conflicts & ids}
        return [f"{a!r} and {b!r} are declared to conflict. Remove one." for a, b in sorted(pairs)]

    @staticmethod
    def _capabilities(specs, providers):
        problems = []
        exclusive = {capability for spec in specs for capability in spec.exclusive}
        for capability in sorted(exclusive):
            names = [specs[i].id for i in providers[capability]]
            if len(names) > 1:
                problems.append(f"Only one add-on may provide {capability!r}, but {names} do. Keep one.")
        for spec in specs:
            for capability in sorted(spec.requires | spec.optional):
                names = [specs[i].id for i in providers.get(capability, ())]
                if not names and capability in spec.requires:
                    problems.append(f"{spec.id!r} requires {capability!r}, but no add-on provides it. Add a provider.")
                elif len(names) > 1 and capability not in exclusive:
                    problems.append(f"{spec.id!r} uses {capability!r}, but {names} all provide it. Keep one.")
        return problems

    @staticmethod
    def _edges(specs, providers):
        """Map each (earlier, later) pair to the reason for that order."""
        ids: Dict[str, List[int]] = {}
        for i, spec in enumerate(specs):
            ids.setdefault(spec.id, []).append(i)
        edges = {}
        for i, spec in enumerate(specs):
            for capability in sorted(spec.requires | spec.optional):
                for j in providers.get(capability, ()):
                    edges.setdefault((j, i), f"{spec.id!r} uses {capability!r} from {specs[j].id!r}")
            for other in sorted(spec.before):
                for j in ids.get(other, ()):
                    edges.setdefault((i, j), f"{spec.id!r} is declared before {other!r}")
            for other in sorted(spec.after):
                for j in ids.get(other, ()):
                    edges.setdefault((j, i), f"{spec.id!r} is declared after {other!r}")
        return edges

    @staticmethod
    def _order(specs: Sequence[AddOnSpec], edges, fixed: int) -> List[int]:
        late = [reason for (first, second), reason in sorted(edges.items()) if second < fixed <= first]
        if late:
            raise AddOnError(
                "Cannot place an add-on before one that is already installed. "
                "Pass them to a single add_on call:\n" + "\n".join(f"- {reason}" for reason in late)
            )
        waiting = {i: {a for a, b in edges if b == i and a >= fixed} for i in range(fixed, len(specs))}
        order = []
        while waiting:
            ready = next((i for i, earlier in waiting.items() if not earlier), None)
            if ready is None:
                raise AddOnError(
                    "Add-on order is circular:\n" + "\n".join(f"- {edges[e]}" for e in AddOnMerger._cycle(waiting))
                )
            order.append(ready)
            del waiting[ready]
            for earlier in waiting.values():
                earlier.discard(ready)
        return order

    @staticmethod
    def _cycle(waiting) -> List[Tuple[int, int]]:
        # Every node left has a predecessor left, so walking back must revisit one.
        path = [next(iter(waiting))]
        while path[-1] not in path[:-1]:
            path.append(min(waiting[path[-1]]))
        loop = path[path.index(path[-1]) :][::-1]
        return list(zip(loop, loop[1:]))
