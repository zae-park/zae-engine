# Development

This documentation describes version @VERSION@, built from commit `@REVISION@`.

- [Roadmap and phase gates](https://github.com/zae-park/zae-engine/blob/dev/TODO.md)
- [Current implementation and verification](https://github.com/zae-park/zae-engine/blob/dev/docs/handoff/CURRENT.md)
- [Contribution and review conventions](https://github.com/zae-park/zae-engine/blob/dev/AGENTS.md)
- [Releases and changes](https://github.com/zae-park/zae-engine/releases)

Public imports, compatibility, and the installed-wheel baseline are reviewed with each implementation. CUDA, full pretrained weights, online loggers, and export/runtime parity are separate verification targets.

Build the documentation using the [documentation contributor guide](https://github.com/zae-park/zae-engine/blob/dev/docs/README.md). Korean and English authored pages are paired by path; generated Python docstrings are retained in their original language.

## Documentation versions

Every version of the package has its own documentation. Select it in the menu at the top of each page.

- [Stable](https://zae-park.github.io/zae-engine/): the latest release, built from main.
- [Dev](https://zae-park.github.io/zae-engine/dev/): the next version, built from the dev branch. It can still change.
- [All versions](https://zae-park.github.io/zae-engine/versions/): also older publications of the same version, with their source commits.

Pages describe the behavior of their own version. Notes such as "Added in version" and "Changed in version" name earlier differences, and [upgrading](../guide/migration.md) collects them.

The file build-info.json of each publication names its version and source commit. A main publication can appear some minutes before the package on PyPI.
